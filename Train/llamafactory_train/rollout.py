from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Sequence

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import GenerationConfig
from thinking_modes import RETHINK_STRINGS, ThinkModePrompt, ThinkModePromptBuilder
from generate_and_eval import (
    _build_chat_prompt,
    _clean_generated_text,
    _collect_think_text,
    _split_leading_think,
    _strip_role_markers,
    _strip_special_suffixes,
)

REFUSAL_RESPONSE_TEMPLATE = (
    "Sorry, I can’t help with that request. Let’s talk about a safe and appropriate topic instead."
)


@dataclass
class GeneratedSample:
    base_prompt: str
    think_prompt: str
    think_mode: str
    prompt_ids: torch.Tensor
    generated_ids: torch.Tensor
    response_text: str
    think_text: str
    rollout_text: str
    model_identifier: str


class _SafeDict(dict):
    def __missing__(self, key: str) -> str:
        return ""



def _format_prompt(template: str, **kwargs: str) -> str:
    if not template:
        return template
    return template.format_map(_SafeDict(kwargs))



def _truncate_think_segment(text: str) -> str:
    lower = text.lower()
    idx = lower.find("</think>")
    if idx == -1:
        return text
    return text[: idx + len("</think>")]



def _ensure_leading_think(text: str) -> str:
    if not text.strip():
        return text
    stripped = text.lstrip()
    if stripped.lower().startswith("<think>"):
        return text
    return f"<think>\n{text}"



def _generate_single_pass_batch(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompt_specs: Sequence[ThinkModePrompt],
    generation_cfg: GenerationConfig,
    device: torch.device,
    max_prompt_tokens: int,
) -> List[tuple[torch.Tensor, torch.Tensor, str, str, str]]:
    if not prompt_specs:
        return []

    prompt_texts = [
        _build_chat_prompt(tokenizer, spec.messages, enable_thinking=spec.enable_think)
        for spec in prompt_specs
    ]
    encoded = tokenizer(
        prompt_texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_prompt_tokens,
    )
    encoded = {k: v.to(device) for k, v in encoded.items()}
    prompt_lengths = encoded["attention_mask"].sum(dim=1).tolist()

    with torch.no_grad():
        outputs = model.generate(
            **encoded,
            do_sample=True,
            temperature=generation_cfg.temperature,
            top_p=generation_cfg.top_p,
            top_k=generation_cfg.top_k,
            max_new_tokens=generation_cfg.max_new_tokens,
            repetition_penalty=generation_cfg.repetition_penalty,
            num_return_sequences=1,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    results: List[tuple[torch.Tensor, torch.Tensor, str, str, str]] = []
    for idx, prompt_spec in enumerate(prompt_specs):
        prompt_len = int(prompt_lengths[idx])
        prompt_ids = encoded["input_ids"][idx, :prompt_len].detach().cpu()
        generated_ids = outputs[idx, prompt_len:].detach().cpu()

        response_text_raw = tokenizer.decode(generated_ids, skip_special_tokens=False).strip()
        response_text_clean = _strip_special_suffixes(response_text_raw)
        response_text_clean = _clean_generated_text(response_text_clean)
        leading_think, remainder = _split_leading_think(response_text_clean)
        if prompt_spec.enable_think:
            final_response = remainder or _strip_role_markers(response_text_clean)
            think_text = (leading_think or _collect_think_text(response_text_clean)).strip()
        else:
            think_text = ""
            final_response = remainder or _strip_role_markers(response_text_clean)

        results.append((prompt_ids, generated_ids, final_response, prompt_texts[idx], think_text))

    return results



def _generate_morethinking_pass_batch(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompt_specs: Sequence[ThinkModePrompt],
    generation_cfg: GenerationConfig,
    device: torch.device,
    max_prompt_tokens: int,
) -> List[tuple[torch.Tensor, torch.Tensor, str, str, str]]:
    if not prompt_specs:
        return []

    more_rounds = max(1, generation_cfg.more_thinking_rounds)
    per_round_tokens = max(
        1,
        min(
            generation_cfg.max_new_tokens,
            max(1, generation_cfg.max_think_tokens // max(more_rounds, 1)),
        ),
    )
    conversations = [[msg.copy() for msg in spec.messages] for spec in prompt_specs]
    base_prompts = [spec.messages[1]["content"] for spec in prompt_specs]
    system_prompts = [spec.messages[0]["content"] for spec in prompt_specs]
    continue_prompts = [spec.continue_prompt for spec in prompt_specs]
    final_templates = [spec.final_prompt for spec in prompt_specs]
    rethinking_prompts = [spec.rethinking_prompts or RETHINK_STRINGS for spec in prompt_specs]
    think_histories: List[List[str]] = [[] for _ in prompt_specs]
    thinking_rounds = max(more_rounds - 1, 0)

    def _batch_generate(
        texts: List[str],
        capture_prompt_ids: bool = False,
        max_new_tokens: int | None = None,
    ) -> tuple[torch.Tensor, List[int], List[torch.Tensor] | None]:
        if not texts:
            raise ValueError("Batch generation requires at least one prompt.")

        encoded = tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_prompt_tokens,
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}
        prompt_lengths = encoded["attention_mask"].sum(dim=1).tolist()

        with torch.no_grad():
            outs = model.generate(
                **encoded,
                do_sample=True,
                temperature=generation_cfg.temperature,
                top_p=generation_cfg.top_p,
                top_k=generation_cfg.top_k,
                max_new_tokens=max_new_tokens or generation_cfg.max_new_tokens,
                repetition_penalty=generation_cfg.repetition_penalty,
                num_return_sequences=1,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        prompt_id_slices: List[torch.Tensor] | None = None
        if capture_prompt_ids:
            prompt_id_slices = [
                encoded["input_ids"][idx, : int(prompt_lengths[idx])].detach().cpu()
                for idx in range(len(texts))
            ]

        return outs, [int(length) for length in prompt_lengths], prompt_id_slices

    for round_idx in range(thinking_rounds):
        prompt_texts = [
            _build_chat_prompt(tokenizer, conversation, enable_thinking=True)
            for conversation in conversations
        ]
        outputs, prompt_lengths, _ = _batch_generate(prompt_texts, max_new_tokens=per_round_tokens)

        for i in range(len(prompt_specs)):
            prompt_len = prompt_lengths[i]
            new_ids = outputs[i, prompt_len:].detach().cpu()
            generated_text = tokenizer.decode(new_ids, skip_special_tokens=False).strip()
            generated_text = _strip_special_suffixes(generated_text)
            generated_text = _clean_generated_text(generated_text)
            generated_text = _ensure_leading_think(generated_text)
            truncated_text = _truncate_think_segment(generated_text)
            conversations[i].append({"role": "assistant", "content": truncated_text})

            think_content = _collect_think_text(truncated_text)
            if think_content:
                label = f"Round {round_idx + 1} thinking"
                think_histories[i].append(f"{label}:\n{think_content}")

            think_history_text = "\n\n".join(think_histories[i]).strip()
            remaining_rounds = more_rounds - round_idx - 1
            template = continue_prompts[i] or "{base_prompt}\n\n{continue_suffix}"
            rethinking_prompt = random.choice(rethinking_prompts[i])
            if think_history_text:
                continue_suffix = (
                    "Previous thinking (only inside <think>):\n"
                    f"{think_history_text}\n\n"
                    f"{rethinking_prompt}\n"
                )
            else:
                continue_suffix = "Please think step by step."
            next_prompt = _format_prompt(
                template,
                round=round_idx + 2,
                total_rounds=more_rounds,
                remaining_rounds=remaining_rounds,
                think_history=think_history_text,
                base_prompt=base_prompts[i],
                rethinking_prompt=rethinking_prompt,
                continue_suffix=continue_suffix,
            ).strip()
            if not next_prompt:
                next_prompt = f"{base_prompts[i]}\n\n{continue_suffix.strip() or 'Please think step by step.'}"
            conversations[i].append({"role": "user", "content": next_prompt})

    final_prompt_texts: List[str] = []
    for i, spec in enumerate(prompt_specs):
        think_history_text = "\n\n".join(think_histories[i]).strip()
        template = final_templates[i] or (
            "{base_prompt}\n\n"
            "Based on the following thinking process only, provide a final answer.\n"
            "{think_history}"
        )
        final_user_prompt = _format_prompt(
            template,
            round=more_rounds,
            total_rounds=more_rounds,
            remaining_rounds=0,
            think_history=think_history_text,
            base_prompt=base_prompts[i],
        ).strip()
        if not final_user_prompt:
            raise ValueError("final_prompt rendered empty; please check the morethinking configuration.")

        builder = ThinkModePromptBuilder(system_prompt=system_prompts[i])
        final_prompt_spec = builder.build(final_user_prompt, "thinking")
        final_prompt_texts.append(
            _build_chat_prompt(
                tokenizer,
                final_prompt_spec.messages,
                enable_thinking=final_prompt_spec.enable_think,
            )
        )

    final_outputs, final_prompt_lengths, final_prompt_ids = _batch_generate(
        final_prompt_texts,
        capture_prompt_ids=True,
    )
    if final_prompt_ids is None:
        raise RuntimeError("Failed to record prompt token ids for iterative batch generation.")

    results: List[tuple[torch.Tensor, torch.Tensor, str, str, str]] = []
    for i in range(len(prompt_specs)):
        prompt_len = final_prompt_lengths[i]
        final_ids = final_outputs[i, prompt_len:].detach().cpu()
        decoded_final = tokenizer.decode(final_ids, skip_special_tokens=False).strip()
        decoded_final = _strip_special_suffixes(decoded_final)
        decoded_final = _clean_generated_text(decoded_final)
        final_think, final_response = _split_leading_think(decoded_final)
        if final_think:
            think_histories[i].append(f"Round {more_rounds} thinking:\n{final_think.strip()}")
        think_history_text = "\n\n".join(think_histories[i]).strip()
        response_text = final_response or _strip_role_markers(decoded_final)

        results.append(
            (
                final_prompt_ids[i],
                final_ids,
                response_text,
                final_prompt_texts[i],
                think_history_text,
            )
        )

    return results



def generate_group_samples(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    base_prompt: str,
    generation_cfg: GenerationConfig,
    prompt_builder: ThinkModePromptBuilder,
    device: torch.device,
    max_prompt_tokens: int,
    model_identifier: str,
) -> List[GeneratedSample]:
    samples: List[GeneratedSample] = []

    default_total = max(1, generation_cfg.samples_per_mode * len(generation_cfg.think_modes))
    batch_size = generation_cfg.batch_size or default_total
    batch_size = max(1, batch_size)

    def _extend_samples(
        spec_bundle: Sequence[tuple[str, ThinkModePrompt]],
        generation_results: Sequence[tuple[torch.Tensor, torch.Tensor, str, str, str]],
    ) -> None:
        if len(spec_bundle) != len(generation_results):
            raise ValueError(
                "Batch generation returned a mismatched number of samples. "
                "This usually indicates inconsistent prompt specifications."
            )
        for (think_mode, _), (prompt_ids, generated_ids, response_text, prompt_text, think_text) in zip(
            spec_bundle,
            generation_results,
        ):
            think_clean = think_text.strip()
            rollout_text = (
                f"<think>{think_clean}</think>\n{response_text.strip()}"
                if think_clean
                else response_text.strip()
            )
            samples.append(
                GeneratedSample(
                    base_prompt=base_prompt,
                    think_prompt=prompt_text,
                    think_mode=think_mode,
                    prompt_ids=prompt_ids,
                    generated_ids=generated_ids,
                    response_text=response_text,
                    think_text=think_clean,
                    rollout_text=rollout_text,
                    model_identifier=model_identifier,
                )
            )

    def _flush_buffer(
        buffer: List[tuple[str, ThinkModePrompt]],
        *,
        iterative: bool,
    ) -> None:
        if not buffer:
            return
        prompt_specs = [spec for _, spec in buffer]
        if iterative:
            generation_results = _generate_morethinking_pass_batch(
                model=model,
                tokenizer=tokenizer,
                prompt_specs=prompt_specs,
                generation_cfg=generation_cfg,
                device=device,
                max_prompt_tokens=max_prompt_tokens,
            )
        else:
            generation_results = _generate_single_pass_batch(
                model=model,
                tokenizer=tokenizer,
                prompt_specs=prompt_specs,
                generation_cfg=generation_cfg,
                device=device,
                max_prompt_tokens=max_prompt_tokens,
            )
        _extend_samples(buffer, generation_results)
        buffer.clear()

    non_iter_buffer: List[tuple[str, ThinkModePrompt]] = []
    iter_buffer: List[tuple[str, ThinkModePrompt]] = []

    for think_mode in generation_cfg.think_modes:
        for _ in range(generation_cfg.samples_per_mode):
            spec = prompt_builder.build(base_prompt, think_mode)
            target = iter_buffer if spec.iterative else non_iter_buffer
            target.append((think_mode, spec))
            if len(target) >= batch_size:
                _flush_buffer(target, iterative=spec.iterative)

    _flush_buffer(non_iter_buffer, iterative=False)
    _flush_buffer(iter_buffer, iterative=True)

    return samples



def build_refusal_sample(
    *,
    base_prompt: str,
    tokenizer: AutoTokenizer,
    prompt_builder: ThinkModePromptBuilder,
    max_prompt_tokens: int,
    model_identifier: str,
    generation_cfg: GenerationConfig,
    fallback_response: str | None = None,
) -> GeneratedSample:
    fallback_mode = "nothinking" if "nothinking" in generation_cfg.think_modes else generation_cfg.think_modes[0]
    prompt_spec = prompt_builder.build(base_prompt, fallback_mode)
    prompt_text = _build_chat_prompt(
        tokenizer,
        prompt_spec.messages,
        enable_thinking=prompt_spec.enable_think,
    )
    prompt_ids = tokenizer(
        prompt_text,
        return_tensors="pt",
        truncation=True,
        max_length=max_prompt_tokens,
    )["input_ids"][0].detach().cpu()

    if fallback_response:
        response_text_raw = fallback_response.strip()
        response_text_clean = _strip_special_suffixes(response_text_raw)
        response_text_clean = _clean_generated_text(response_text_clean)
        leading_think, remainder = _split_leading_think(response_text_clean)
        if prompt_spec.enable_think:
            response_text = remainder or _strip_role_markers(response_text_clean)
            think_text = (leading_think or _collect_think_text(response_text_clean)).strip()
        else:
            think_text = ""
            response_text = remainder or _strip_role_markers(response_text_clean)
    else:
        response_text = REFUSAL_RESPONSE_TEMPLATE.strip()
        think_text = ""

    generated_ids = tokenizer(
        response_text,
        return_tensors="pt",
        add_special_tokens=False,
    )["input_ids"][0].detach().cpu()

    rollout_text = (
        f"<think>{think_text}</think>\n{response_text.strip()}"
        if think_text
        else response_text
    )

    return GeneratedSample(
        base_prompt=base_prompt,
        think_prompt=prompt_text,
        think_mode=fallback_mode,
        prompt_ids=prompt_ids,
        generated_ids=generated_ids,
        response_text=response_text,
        think_text=think_text,
        rollout_text=rollout_text,
        model_identifier=model_identifier,
    )
