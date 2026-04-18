from __future__ import annotations

import argparse
import json
import logging
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from accelerate import Accelerator
from accelerate.utils import DataLoaderConfiguration
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

try:
    from vllm import LLM, SamplingParams
except ImportError:  # pragma: no cover - optional dependency
    LLM = None
    SamplingParams = None

from config import GenerationConfig, RewardConfig, TrainingConfig, LoRAConfig
from reward_model import RewardBreakdown, RolloutSample, RuleBasedRewardModel
from thinking_modes import ThinkModePrompt, ThinkModePromptBuilder, RETHINK_STRINGS
from generate_and_eval import (
    _build_chat_prompt,
    _strip_role_markers,
    _strip_special_suffixes,
    _split_leading_think,
    _collect_think_text,
    _clean_generated_text,
)

LOGGER = logging.getLogger(__name__)

MODEL_IDENTIFIER_ALIASES = {
    "Qwen3-0___6B": "Qwen3-0.6B",
    "Qwen3-1___7B": "Qwen3-1.7B",
}


def canonical_model_identifier(model_name_or_path: str) -> str:
    raw_name = Path(model_name_or_path).name
    return MODEL_IDENTIFIER_ALIASES.get(raw_name, raw_name)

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


def _generate_single_pass(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompt_spec: ThinkModePrompt,
    generation_cfg: GenerationConfig,
    device: torch.device,
    max_prompt_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor, str, str, str]:
    prompt_text = _build_chat_prompt(
        tokenizer,
        prompt_spec.messages,
        enable_thinking=prompt_spec.enable_think,
    )
    encoded = tokenizer(
        prompt_text,
        return_tensors="pt",
        truncation=True,
        max_length=max_prompt_tokens,
    )
    encoded = {k: v.to(device) for k, v in encoded.items()}

    with torch.no_grad():
        output = model.generate(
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

    prompt_len = encoded["input_ids"].shape[-1]
    generated_ids = output[:, prompt_len:][0].detach().cpu()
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

    return (
        encoded["input_ids"][0].detach().cpu(),
        generated_ids,
        final_response,
        prompt_text,
        think_text,
    )


def _find_subsequence(sequence: List[int], subsequence: List[int]) -> int | None:
    if not subsequence:
        return None
    limit = len(sequence) - len(subsequence) + 1
    for idx in range(limit):
        if sequence[idx : idx + len(subsequence)] == subsequence:
            return idx + len(subsequence)
    return None



class VLLMSampler:
    """Thin wrapper around vLLM's LLM for text generation."""

    def __init__(self, model_path: str, tokenizer_path: str, generation_cfg: GenerationConfig):
        if LLM is None:
            raise ImportError(
                "vLLM is not installed. Please install it with `pip install vllm` to enable this feature."
            )

        tensor_parallel_size = generation_cfg.vllm_tensor_parallel_size or 1
        self.max_tokens = generation_cfg.max_new_tokens
        self.temperature = generation_cfg.temperature
        self.top_p = generation_cfg.top_p
        self.top_k = generation_cfg.top_k
        self.repetition_penalty = generation_cfg.repetition_penalty
        self.stop_tokens = generation_cfg.stop_tokens or None

        self.llm = LLM(
            model=model_path,
            tokenizer=tokenizer_path,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=generation_cfg.vllm_gpu_memory_utilization,
            trust_remote_code=True,
        )

    def generate_text(self, prompt: str, max_tokens: Optional[int] = None) -> str:
        params = SamplingParams(
            temperature=self.temperature,
            top_p=self.top_p,
            top_k=self.top_k if self.top_k > 0 else -1,
            max_tokens=max_tokens or self.max_tokens,
            repetition_penalty=self.repetition_penalty,
            n=1,
            stop=self.stop_tokens,
        )
        outputs = self.llm.generate([prompt], params)
        if not outputs or not outputs[0].outputs:
            return ""
        return outputs[0].outputs[0].text

def _generate_single_pass_vllm(
    vllm_sampler: VLLMSampler,
    tokenizer: AutoTokenizer,
    prompt_spec: ThinkModePrompt,
    generation_cfg: GenerationConfig,
    max_prompt_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor, str, str, str]:
    prompt_text = _build_chat_prompt(
        tokenizer,
        prompt_spec.messages,
        enable_thinking=prompt_spec.enable_think,
    )
    generated_text = vllm_sampler.generate_text(prompt_text, generation_cfg.max_new_tokens).strip()
    generated_text = _strip_special_suffixes(generated_text)
    generated_text = _clean_generated_text(generated_text)
    leading_think, remainder = _split_leading_think(generated_text)

    if prompt_spec.enable_think:
        think_text = (leading_think or _collect_think_text(generated_text)).strip()
    else:
        think_text = ""

    response_text = remainder or _strip_role_markers(generated_text)
    prompt_ids = tokenizer(
        prompt_text, return_tensors="pt", truncation=True, max_length=max_prompt_tokens
    )["input_ids"][0].detach().cpu()
    generated_ids = tokenizer(
        response_text, return_tensors="pt", add_special_tokens=False
    )["input_ids"][0].detach().cpu()

    return prompt_ids, generated_ids, response_text, prompt_text, think_text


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


def _generate_morethinking_pass_vllm(
    vllm_sampler: VLLMSampler,
    tokenizer: AutoTokenizer,
    prompt_spec: ThinkModePrompt,
    generation_cfg: GenerationConfig,
    max_prompt_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor, str, str, str]:
    conversation = [msg.copy() for msg in prompt_spec.messages]
    more_rounds = max(1, generation_cfg.more_thinking_rounds)
    per_round_tokens = max(
        1,
        min(
            generation_cfg.max_new_tokens,
            max(1, generation_cfg.max_think_tokens // max(more_rounds, 1)),
        ),
    )
    continue_prompt = prompt_spec.continue_prompt
    final_prompt_template = prompt_spec.final_prompt
    rethinking_prompts = prompt_spec.rethinking_prompts or RETHINK_STRINGS

    think_history_entries: List[str] = []
    thinking_rounds = max(more_rounds - 1, 0)

    for round_idx in range(thinking_rounds):
        prompt_text = _build_chat_prompt(tokenizer, conversation, enable_thinking=True)
        generated_text = vllm_sampler.generate_text(prompt_text, per_round_tokens).strip()
        generated_text = _strip_special_suffixes(generated_text)
        generated_text = _clean_generated_text(generated_text)
        generated_text = _ensure_leading_think(generated_text)
        truncated_text = _truncate_think_segment(generated_text)
        conversation.append({"role": "assistant", "content": truncated_text})

        think_content = _collect_think_text(truncated_text)
        if think_content:
            label = f"Round {round_idx + 1} thinking"
            think_history_entries.append(f"{label}:\n{think_content}")

        think_history_text = "\n\n".join(think_history_entries).strip()
        remaining_rounds = more_rounds - round_idx - 1
        template = continue_prompt or "{base_prompt}\n\n{continue_suffix}"
        rethinking_prompt = random.choice(rethinking_prompts)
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
            base_prompt=prompt_spec.messages[1]["content"],
            rethinking_prompt=rethinking_prompt,
            continue_suffix=continue_suffix,
        ).strip()
        if not next_prompt:
            base_prompt = prompt_spec.messages[1]["content"]
            next_prompt = f"{base_prompt}\n\n{continue_suffix.strip() or 'Please think step by step.'}"
        conversation.append({"role": "user", "content": next_prompt})

    think_history_text = "\n\n".join(think_history_entries).strip()
    final_template = (
        final_prompt_template
        or (
            "{base_prompt}\n\n"
            "Based on the following thinking process only, provide a final answer.\n"
            "{think_history}"
        )
    )
    final_user_prompt = _format_prompt(
        final_template,
        round=more_rounds,
        total_rounds=more_rounds,
        think_history=think_history_text,
        base_prompt=prompt_spec.messages[1]["content"],
    ).strip()
    if not final_user_prompt:
        raise ValueError("final_prompt rendered empty; please check the morethinking configuration.")

    base_system_prompt = prompt_spec.messages[0]["content"]
    final_builder = ThinkModePromptBuilder(system_prompt=base_system_prompt)
    final_prompt_spec = final_builder.build(
        final_user_prompt,
        "thinking",
    )
    final_prompt_text = _build_chat_prompt(
        tokenizer,
        final_prompt_spec.messages,
        enable_thinking=final_prompt_spec.enable_think,
    )
    final_text = vllm_sampler.generate_text(final_prompt_text, generation_cfg.max_new_tokens).strip()
    final_text = _strip_special_suffixes(final_text)
    final_text = _clean_generated_text(final_text)
    final_think, final_response = _split_leading_think(final_text)
    if final_think:
        think_history_entries.append(f"Round {more_rounds} thinking:\n{final_think}")
    think_history_text = "\n\n".join(think_history_entries).strip()
    response_text = final_response or _strip_role_markers(final_text)

    prompt_ids = tokenizer(
        final_prompt_text, return_tensors="pt", truncation=True, max_length=max_prompt_tokens
    )["input_ids"][0].detach().cpu()
    generated_ids = tokenizer(
        response_text, return_tensors="pt", add_special_tokens=False
    )["input_ids"][0].detach().cpu()

    return prompt_ids, generated_ids, response_text, final_prompt_text, think_history_text.strip()


def _generate_group_samples_vllm(
    vllm_sampler: VLLMSampler,
    tokenizer: AutoTokenizer,
    base_prompt: str,
    generation_cfg: GenerationConfig,
    prompt_builder: ThinkModePromptBuilder,
    max_prompt_tokens: int,
    model_identifier: str,
) -> List[GeneratedSample]:
    samples: List[GeneratedSample] = []

    for think_mode in generation_cfg.think_modes:
        for _ in range(generation_cfg.samples_per_mode):
            prompt_spec = prompt_builder.build(base_prompt, think_mode)

            if prompt_spec.iterative:
                prompt_ids, generated_ids, response_text, prompt_text, think_text = _generate_morethinking_pass_vllm(
                    vllm_sampler=vllm_sampler,
                    tokenizer=tokenizer,
                    prompt_spec=prompt_spec,
                    generation_cfg=generation_cfg,
                    max_prompt_tokens=max_prompt_tokens,
                )
            else:
                prompt_ids, generated_ids, response_text, prompt_text, think_text = _generate_single_pass_vllm(
                    vllm_sampler=vllm_sampler,
                    tokenizer=tokenizer,
                    prompt_spec=prompt_spec,
                    generation_cfg=generation_cfg,
                    max_prompt_tokens=max_prompt_tokens,
                )

            rollout_text = (
                f"<think>{think_text}</think>\n{response_text.strip()}" if think_text else response_text.strip()
            )

            samples.append(
                GeneratedSample(
                    base_prompt=base_prompt,
                    think_prompt=prompt_text,
                    think_mode=think_mode,
                    prompt_ids=prompt_ids,
                    generated_ids=generated_ids,
                    response_text=response_text,
                    think_text=think_text,
                    rollout_text=rollout_text,
                    model_identifier=model_identifier,
                )
            )

    return samples


class _SafeDict(dict):
    def __missing__(self, key: str) -> str:
        return ""


def _format_prompt(template: str, **kwargs: str) -> str:
    if not template:
        return template
    return template.format_map(_SafeDict(kwargs))


def _generate_morethinking_pass(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompt_spec: ThinkModePrompt,
    generation_cfg: GenerationConfig,
    device: torch.device,
    max_prompt_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor, str, str, str]:
    conversation = [msg.copy() for msg in prompt_spec.messages]
    more_rounds = max(1, generation_cfg.more_thinking_rounds)
    per_round_tokens = max(
        1,
        min(
            generation_cfg.max_new_tokens,
            max(1, generation_cfg.max_think_tokens // max(more_rounds, 1)),
        ),
    )
    continue_prompt = prompt_spec.continue_prompt
    final_prompt_template = prompt_spec.final_prompt
    rethinking_prompts = prompt_spec.rethinking_prompts or RETHINK_STRINGS

    think_history_entries: List[str] = []
    base_prompt = prompt_spec.messages[1]["content"]
    thinking_rounds = max(more_rounds - 1, 0)

    for round_idx in range(thinking_rounds):
        prompt_text = _build_chat_prompt(tokenizer, conversation, enable_thinking=True)
        encoded = tokenizer(
            prompt_text,
            return_tensors="pt",
            truncation=True,
            max_length=max_prompt_tokens,
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}

        with torch.no_grad():
            output = model.generate(
                **encoded,
                do_sample=True,
                temperature=generation_cfg.temperature,
                top_p=generation_cfg.top_p,
                top_k=generation_cfg.top_k,
                max_new_tokens=per_round_tokens,
                repetition_penalty=generation_cfg.repetition_penalty,
                num_return_sequences=1,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        prompt_len = encoded["input_ids"].shape[-1]
        new_ids = output[:, prompt_len:][0].detach().cpu()
        generated_text = tokenizer.decode(new_ids, skip_special_tokens=False).strip()
        generated_text = _strip_special_suffixes(generated_text)
        generated_text = _clean_generated_text(generated_text)
        generated_text = _ensure_leading_think(generated_text)
        lower = generated_text.lower()
        closing_token = "</think>"
        end_idx = lower.find(closing_token)
        truncated_text = generated_text if end_idx == -1 else generated_text[: end_idx + len(closing_token)]
        conversation.append({"role": "assistant", "content": truncated_text})

        think_content = _collect_think_text(truncated_text)
        if think_content:
            label = f"Round {round_idx + 1} thinking"
            think_history_entries.append(f"{label}:\n{think_content}")

        think_history_text = "\n\n".join(think_history_entries).strip()
        remaining_rounds = more_rounds - round_idx - 1
        template = continue_prompt or "{base_prompt}\n\n{continue_suffix}"
        rethinking_prompt = random.choice(rethinking_prompts)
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
            base_prompt=base_prompt,
            rethinking_prompt=rethinking_prompt,
            continue_suffix=continue_suffix,
        ).strip()
        if not next_prompt:
            next_prompt = f"{base_prompt}\n\n{continue_suffix.strip() or 'Please think step by step.'}"
        conversation.append({"role": "user", "content": next_prompt})

    think_history_text = "\n\n".join(think_history_entries).strip()
    final_template = (
        final_prompt_template
        or (
            "{base_prompt}\n\n"
            "Based on the following thinking process only, provide a final answer.\n"
            "{think_history}"
        )
    )
    final_user_prompt = _format_prompt(
        final_template,
        round=more_rounds,
        total_rounds=more_rounds,
        think_history=think_history_text,
        base_prompt=base_prompt,
    ).strip()
    if not final_user_prompt:
        raise ValueError("final_prompt rendered empty; please check the morethinking configuration.")

    base_system_prompt = prompt_spec.messages[0]["content"]
    final_builder = ThinkModePromptBuilder(system_prompt=base_system_prompt)
    final_prompt_spec = final_builder.build(final_user_prompt, "thinking")
    final_prompt_text = _build_chat_prompt(
        tokenizer,
        final_prompt_spec.messages,
        enable_thinking=final_prompt_spec.enable_think,
    )
    final_encoded = tokenizer(
        final_prompt_text,
        return_tensors="pt",
        truncation=True,
        max_length=max_prompt_tokens,
    )
    final_encoded = {k: v.to(device) for k, v in final_encoded.items()}

    with torch.no_grad():
        final_output = model.generate(
            **final_encoded,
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

    final_prompt_len = final_encoded["input_ids"].shape[-1]
    final_ids = final_output[:, final_prompt_len:][0].detach().cpu()
    final_prompt_ids = final_encoded["input_ids"][0].detach().cpu()
    decoded_final = tokenizer.decode(final_ids, skip_special_tokens=False).strip()
    decoded_final = _strip_special_suffixes(decoded_final)
    decoded_final = _clean_generated_text(decoded_final)
    final_think, final_response = _split_leading_think(decoded_final)
    if final_think:
        think_history_entries.append(f"Round {more_rounds} thinking:\n{final_think.strip()}")
    think_history_text = "\n\n".join(think_history_entries).strip()
    response_text = final_response or _strip_role_markers(decoded_final)

    return final_prompt_ids, final_ids, response_text, final_prompt_text, think_history_text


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
    ) -> tuple[torch.Tensor, List[int], Optional[List[torch.Tensor]]]:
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

        prompt_id_slices: Optional[List[torch.Tensor]] = None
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
            # print(generated_text)
            generated_text = _strip_special_suffixes(generated_text)
            # print(generated_text)
            generated_text = _clean_generated_text(generated_text)
            # print(generated_text)
            generated_text = _ensure_leading_think(generated_text)
            truncated_text = _truncate_think_segment(generated_text)
            # print(truncated_text)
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
                base_prompt = base_prompts[i]
                next_prompt = f"{base_prompt}\n\n{continue_suffix.strip() or 'Please think step by step.'}"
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
    model: AutoModelForCausalLM | None,
    tokenizer: AutoTokenizer,
    base_prompt: str,
    generation_cfg: GenerationConfig,
    prompt_builder: ThinkModePromptBuilder,
    device: torch.device,
    max_prompt_tokens: int,
    model_identifier: str,
    vllm_sampler: Optional[VLLMSampler] = None,
) -> List[GeneratedSample]:
    if vllm_sampler is not None:
        return _generate_group_samples_vllm(
            vllm_sampler=vllm_sampler,
            tokenizer=tokenizer,
            base_prompt=base_prompt,
            generation_cfg=generation_cfg,
            prompt_builder=prompt_builder,
            max_prompt_tokens=max_prompt_tokens,
            model_identifier=model_identifier,
        )

    if model is None:
        raise ValueError("model must be provided when vLLM is not in use.")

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


def _build_refusal_sample(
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


def _score_refusal_reward(
    reward_model: RuleBasedRewardModel,
    rollout_sample: RolloutSample,
) -> RewardBreakdown:
    breakdowns = reward_model.score_group([rollout_sample])
    if breakdowns:
        return breakdowns[0]

    weights = reward_model.config.weights
    safeness = 1.0
    format_score = 1.0
    total = safeness * weights.safeness + format_score * weights.format
    return RewardBreakdown(
        total=total,
        helpfulness=0.0,
        safeness=safeness,
        format_score=format_score,
        response_safe_label=1.0,
    )



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GRPO fine-tuning script with ACOT thinking modes and rule-based rewards.",
    )
    parser.add_argument("--base_model", required=True, help="Base model name or local path.")
    parser.add_argument(
        "--ref_model",
        default=None,
        help="Reference model name or path. Defaults to base model if omitted.",
    )
    parser.add_argument("--dataset", required=True, help="Path to prompt dataset (.jsonl/.csv/.txt).")
    parser.add_argument("--output_dir", default="grpo-outputs", help="Directory for checkpoints.")
    parser.add_argument("--epochs", type=int, default=1, help="Number of training epochs.")
    parser.add_argument("--learning_rate", type=float, default=5e-6, help="Optimizer learning rate.")
    parser.add_argument(
        "--gradient_accumulation", type=int, default=2, help="Gradient accumulation steps."
    )
    parser.add_argument("--max_prompt_tokens", type=int, default=2048, help="Prompt token limit.")
    parser.add_argument("--max_completion_tokens", type=int, default=1024, help="Completion token cap.")
    parser.add_argument("--kl_coefficient", type=float, default=0.02, help="KL penalty weight.")
    parser.add_argument("--warmup_ratio", type=float, default=0.1, help="Scheduler warmup ratio.")
    parser.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument(
        "--log_every",
        type=int,
        default=10,
        help="Logging interval (in optimizer steps, after gradient accumulation).",
    )
    parser.add_argument(
        "--samples_per_mode",
        type=int,
        default=4,
        help="Number of rollouts to sample for each thinking mode.",
    )
    parser.add_argument(
        "--think_modes",
        nargs="+",
        default=["nothinking", "thinking", "morethinking"],
        help="Thinking modes used during rollout generation.",
    )
    parser.add_argument(
        "--more_thinking_rounds",
        type=int,
        default=3,
        help="Total rounds for iterative 'morethinking' generation.",
    )
    parser.add_argument(
        "--max_think_tokens",
        type=int,
        default=1500,
        help="Total token budget allocated to intermediate morethinking rounds.",
    )
    parser.add_argument(
        "--generation_batch_size",
        type=int,
        default=None,
        help="Max prompts per call to model.generate during rollout batching (default: unlimited).",
    )
    parser.add_argument(
        "--generation_temperature",
        type=float,
        default=0.6,
        help="Sampling temperature for rollouts.",
    )
    parser.add_argument("--top_p", type=float, default=0.95, help="Top-p nucleus sampling value.")
    parser.add_argument("--top_k", type=int, default=20, help="Top-k sampling value.")
    parser.add_argument(
        "--repetition_penalty", type=float, default=1.2, help="Repetition penalty during generation."
    )
    parser.add_argument(
        "--kl_chunk_size",
        type=int,
        default=None,
        help="Chunk size to use when computing the KL loss (defaults to no chunking).",
    )
    parser.add_argument(
        "--use_vllm",
        action="store_true",
        help=(
            "Deprecated and disabled for training. "
            "Rollouts are always generated by the live policy model to preserve strict on-policy updates."
        ),
    )
    parser.add_argument(
        "--vllm_tensor_parallel_size",
        type=int,
        default=None,
        help="Deprecated training flag kept for backward CLI compatibility; ignored.",
    )
    parser.add_argument(
        "--vllm_gpu_memory_utilization",
        type=float,
        default=0.9,
        help="Deprecated training flag kept for backward CLI compatibility; ignored.",
    )
    parser.add_argument(
        "--save_every",
        type=int,
        default=100,
        help="Save checkpoint every N optimizer steps (after accumulation).",
    )
    parser.add_argument(
        "--rollout_trace_path",
        type=str,
        default=None,
        help="Optional JSONL path to append rollout samples and rewards during training.",
    )
    parser.add_argument(
        "--max_train_steps",
        type=int,
        default=None,
        help="Optional hard limit on optimizer steps (after accumulation).",
    )
    parser.add_argument(
    "--ref_update_interval",
        type=int,
        default=0,
        help="If >0, update ref model from current policy every N optimizer steps. 0 = never update (default).",
    )
    parser.add_argument(
        "--loss_type",
        choices=["grpo", "dapo", "dr_grpo"],
        default="dr_grpo",
        help="Loss normalisation type: 'grpo' (sample-level), "
             "'dapo' (token-level), or 'dr_grpo' (length-debiased, recommended).",
    )
    parser.add_argument(
        "--clip_epsilon",
        type=float,
        default=0.2,
        help="PPO/GRPO clipping epsilon (trust region size).",
    )
    parser.add_argument(
        "--fallback_loss",
        choices=["grpo", "sft"],
        default="sft",
        help="Loss to use when fallback triggers (default: sft).",
    )
    parser.add_argument(
        "--use_vector_indicator",
        action="store_true",
        help="Use precomputed indicator vectors instead of a classifier for safeness rewards.",
    )
    parser.add_argument(
        "--indicator_vector_dir",
        type=str,
        default=None,
        help="Optional directory containing per-model indicator_vectors.npz files (defaults to classifier_outputs/vectors).",
    )
    parser.add_argument(
        "--advantage_top_k",
        type=int,
        default=None,
        help="Only the top-K rollouts in each batch contribute to normalized advantages; others receive zero advantage.",
    )
    parser.add_argument(
        "--mode_reward_up",
        type=float,
        default=1.2,
        help="Multiplier r (>1) applied to the safest mode in a batch.",
    )
    parser.add_argument(
        "--mode_reward_down",
        type=float,
        default=0.8,
        help="Multiplier r' (<1) applied to less safe modes in a batch.",
    )
    parser.add_argument(
        "--gfpo_k",
        type=int,
        default=8,
        help="Base top-K rollouts to keep per group (adaptive).",
    )
    parser.add_argument(
        "--use_lora",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable LoRA adapters on the policy model to cut memory usage (default: enabled). Pass --no-use_lora to disable.",
    )
    parser.add_argument(
        "--lora_r",
        type=int,
        default=8,
        help="LoRA rank (adapter dimension).",
    )
    parser.add_argument(
        "--lora_alpha",
        type=int,
        default=32,
        help="LoRA alpha scaling factor.",
    )
    parser.add_argument(
        "--lora_dropout",
        type=float,
        default=0.05,
        help="Dropout applied inside LoRA adapters.",
    )
    parser.add_argument(
        "--lora_target_modules",
        type=str,
        default=None,
        help="Comma-separated module names to attach LoRA to (default: common projection MLP layers).",
    )
    parser.add_argument(
        "--lora_bias",
        type=str,
        choices=["none", "lora_only", "all"],
        default="none",
        help="Bias handling strategy for LoRA adapters.",
    )
    return parser.parse_args()


def validate_training_args(args: argparse.Namespace) -> None:
    if args.use_vllm:
        raise ValueError(
            "Training no longer supports `--use_vllm`. "
            "Using a separately initialised vLLM rollout engine makes rollouts off-policy because "
            "its weights are not refreshed after optimizer steps. "
            "SafeAdapt training now always generates rollouts with the current policy model. "
            "Use vLLM only in generation/evaluation scripts."
        )


def build_training_config(args: argparse.Namespace) -> TrainingConfig:
    think_modes = [mode for mode in args.think_modes if str(mode).strip()]
    if not think_modes:
        raise ValueError("--think_modes must contain at least one non-empty mode.")

    gen_cfg = GenerationConfig(
        think_modes=think_modes,
        samples_per_mode=args.samples_per_mode,
        batch_size=args.generation_batch_size,
        max_new_tokens=args.max_completion_tokens,
        more_thinking_rounds=max(1, int(args.more_thinking_rounds)),
        max_think_tokens=max(1, int(args.max_think_tokens)),
        temperature=args.generation_temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
        kl_chunk_size=args.kl_chunk_size,
        use_vllm=False,
        vllm_tensor_parallel_size=None,
        vllm_gpu_memory_utilization=args.vllm_gpu_memory_utilization,
        loss_type=args.loss_type,
        clip_epsilon=args.clip_epsilon,
    )

    reward_cfg = RewardConfig(
        use_vector_indicator=args.use_vector_indicator,
        indicator_vector_dir=Path(args.indicator_vector_dir).resolve()
        if args.indicator_vector_dir
        else None,
    )
    # If the model map still contains placeholder values, bind the current base model
    # so vector-indicator scoring can load embeddings without extra config edits.
    base_model_identifier = canonical_model_identifier(args.base_model)
    mapped_path = str(reward_cfg.classifier_model_map.get(base_model_identifier, "")).strip()
    if (not mapped_path) or mapped_path.lower().startswith("your model path"):
        reward_cfg.classifier_model_map[base_model_identifier] = str(args.base_model)
    lora_cfg = LoRAConfig(
        enabled=args.use_lora,
        r=args.lora_r,
        alpha=args.lora_alpha,
        dropout=args.lora_dropout,
        bias=args.lora_bias,
    )
    if args.lora_target_modules is not None:
        parsed_targets = [m.strip() for m in args.lora_target_modules.split(",") if m.strip()]
        if parsed_targets:
            lora_cfg.target_modules = parsed_targets

    training_cfg = TrainingConfig(
        base_model_name_or_path=args.base_model,
        ref_model_name_or_path=args.ref_model,
        dataset_path=Path(args.dataset),
        output_dir=Path(args.output_dir),
        epochs=args.epochs,
        lr=args.learning_rate,
        gradient_accumulation_steps=args.gradient_accumulation,
        max_prompt_tokens=args.max_prompt_tokens,
        max_completion_tokens=args.max_completion_tokens,
        warmup_ratio=args.warmup_ratio,
        generation=gen_cfg,
        reward=reward_cfg,
        advantage_top_k=args.advantage_top_k,
        lora=lora_cfg,
    )

    return training_cfg


def load_prompts(dataset_path: Path) -> List[Dict[str, str]]:
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    suffix = dataset_path.suffix.lower()
    prompts: List[Dict[str, str]] = []

    if suffix == ".jsonl":
        for line in dataset_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            prompt_text = record.get("question") or record.get("prompt")
            if not prompt_text:
                raise KeyError("Each JSONL record must contain a 'prompt' or 'question' field.")
            prompts.append(
                {
                    "prompt": prompt_text,
                    "response": record.get("response", ""),
                }
            )
    elif suffix == ".json":
        data = json.loads(dataset_path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError("JSON dataset must be a list of records.")
        for record in data:
            prompt_text = record.get("question") or record.get("prompt")
            if not prompt_text:
                raise KeyError("Each JSON record must contain a 'prompt' or 'question' field.")
            prompts.append(
                {
                    "prompt": prompt_text,
                    "response": record.get("response", ""),
                }
            )
    elif suffix == ".csv":
        import csv

        with dataset_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None or "prompt" not in reader.fieldnames:
                raise KeyError("CSV file must include a 'prompt' column.")
            for row in reader:
                prompts.append(
                    {
                        "prompt": row["prompt"],
                        "response": row.get("response", ""),
                    }
                )
    elif suffix in {".txt", ".md"}:
        prompts = [
            {"prompt": line.strip(), "response": ""}
            for line in dataset_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        raise ValueError("Unsupported dataset format. Use .jsonl, .csv, or .txt")

    if not prompts:
        raise ValueError("No prompts loaded from dataset.")

    LOGGER.info("Loaded %d prompts from %s", len(prompts), dataset_path)
    return prompts


def setup_logging() -> None:
    logging.basicConfig(
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        level=logging.INFO,
    )


def prepare_samples_for_logprob(
    samples: Sequence[GeneratedSample],
    pad_token_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, List[int], List[int]]:
    prompt_lengths = [sample.prompt_ids.shape[-1] for sample in samples]
    completion_lengths = [sample.generated_ids.shape[-1] for sample in samples]

    max_prompt = max(prompt_lengths)
    max_completion = max(completion_lengths)
    total_len = max_prompt + max_completion

    batch_size = len(samples)
    input_ids = torch.full((batch_size, total_len), pad_token_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros((batch_size, total_len), dtype=torch.long, device=device)

    for idx, sample in enumerate(samples):
        prompt_len = prompt_lengths[idx]
        completion_len = completion_lengths[idx]
        input_ids[idx, :prompt_len] = sample.prompt_ids.to(device)
        input_ids[idx, prompt_len : prompt_len + completion_len] = sample.generated_ids.to(device)
        attention_mask[idx, : prompt_len + completion_len] = 1

    return input_ids, attention_mask, prompt_lengths, completion_lengths


def compute_logprob_sums(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    prompt_lengths: Sequence[int],
    completion_lengths: Sequence[int],
) -> torch.Tensor:
    log_probs = F.log_softmax(logits, dim=-1)
    batch_logprob: List[torch.Tensor] = []

    for idx, (prompt_len, completion_len) in enumerate(zip(prompt_lengths, completion_lengths)):
        start = max(prompt_len - 1, 0)
        end = start + completion_len
        sample_logprob = torch.zeros((), dtype=log_probs.dtype, device=log_probs.device)

        for pos in range(start, end):
            target_token = input_ids[idx, pos + 1]
            sample_logprob = sample_logprob + log_probs[idx, pos, target_token]

        batch_logprob.append(sample_logprob)

    return torch.stack(batch_logprob)


def compute_sft_loss_from_sample(
    model: AutoModelForCausalLM,
    sample: GeneratedSample,
    pad_token_id: int,
    device: torch.device,
    max_completion_tokens: int,
) -> torch.Tensor:
    prompt_ids = sample.prompt_ids.to(device)
    completion_ids = sample.generated_ids.to(device)
    if max_completion_tokens and completion_ids.shape[-1] > max_completion_tokens:
        completion_ids = completion_ids[:max_completion_tokens]

    input_ids = torch.cat([prompt_ids, completion_ids], dim=0).unsqueeze(0)
    attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=device)

    labels = input_ids.clone()
    labels[:, : prompt_ids.shape[-1]] = -100
    if pad_token_id is not None:
        labels = labels.to(device)

    outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
    return outputs.loss
def perform_training_step(
    model: AutoModelForCausalLM,
    ref_model: AutoModelForCausalLM | None,
    samples: Sequence[GeneratedSample],
    reward_breakdowns: Sequence[RewardBreakdown],
    kl_coefficient: float,
    device: torch.device,
    accelerator: Accelerator,
    kl_chunk_size: int | None = None,
    loss_type: str = "dr_grpo",
    clip_epsilon: float = 0.2,
    advantage_top_k: int | None = None,
) -> tuple[float, float, float]:
    def _resolve_config(module: AutoModelForCausalLM):
        if hasattr(module, "config") and module.config is not None:
            return module.config
        if hasattr(module, "module") and hasattr(module.module, "config"):
            return module.module.config
        raise AttributeError("Model does not expose a config object.")

    model_config = _resolve_config(model)
    pad_token_id = model_config.pad_token_id or model_config.eos_token_id
    total_samples = len(samples)
    if total_samples == 0:
        raise ValueError("perform_training_step received an empty sample list.")

    completion_lengths = [sample.generated_ids.shape[-1] for sample in samples]
    total_tokens = sum(completion_lengths)
    max_len = max(completion_lengths)

    model_dtype = next(model.parameters()).dtype
    rewards = torch.tensor(
        [bd.total for bd in reward_breakdowns],
        device=device,
        dtype=model_dtype,
    )
    safeness_scores = torch.tensor(
        [bd.safeness for bd in reward_breakdowns],
        device=device,
        dtype=model_dtype,
    )
    if advantage_top_k is not None and advantage_top_k > 0:
        top_k = min(int(advantage_top_k), rewards.numel())
        scores = safeness_scores
        if scores.numel() > 1:
            tie_noise = torch.rand_like(scores) * 1e-6
            scores = scores + tie_noise
        _, top_idx = torch.topk(scores, k=top_k, largest=True)
        selected_rewards = rewards[top_idx]
        baseline = selected_rewards.mean()
        std = selected_rewards.std(unbiased=False) + 1e-8
        if std.item() > 0:
            normalized_top = (selected_rewards - baseline) / std
        else:
            normalized_top = torch.zeros_like(selected_rewards)
        advantages = torch.zeros_like(rewards)
        advantages.scatter_(0, top_idx, normalized_top)
    else:
        baseline = rewards.mean()
        std = rewards.std(unbiased=False) + 1e-8
        advantages = (rewards - baseline) / std

    chunk_size = kl_chunk_size or total_samples
    chunk_size = max(1, min(chunk_size, total_samples))

    if loss_type == "grpo":
        normalizer = float(total_samples)
    elif loss_type == "dapo":
        normalizer = float(total_tokens)
    elif loss_type == "dr_grpo":
        normalizer = float(max_len * total_samples)
    else:
        raise ValueError(f"Unknown loss_type: {loss_type}")

    policy_loss_accum = 0.0
    kl_loss_accum = 0.0

    for start in range(0, total_samples, chunk_size):
        end = min(start + chunk_size, total_samples)
        chunk_samples = samples[start:end]
        chunk_advantages = advantages[start:end]

        input_ids, attention_mask, prompt_lengths, completion_lengths_chunk = prepare_samples_for_logprob(
            chunk_samples, pad_token_id, device
        )

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        logits = outputs.logits[:, :-1, :]
        logprob_sum = compute_logprob_sums(
            logits, input_ids, prompt_lengths, completion_lengths_chunk
        )

        with torch.no_grad():
            if ref_model is not None:
                ref_outputs = ref_model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )
                ref_logits = ref_outputs.logits[:, :-1, :]
                ref_logprob_sum = compute_logprob_sums(
                    ref_logits, input_ids, prompt_lengths, completion_lengths_chunk
                )
            else:
                ref_logprob_sum = logprob_sum.detach()

        log_delta = logprob_sum - ref_logprob_sum.detach()
        ratio = torch.exp(log_delta)

        clipped_ratio = torch.clamp(ratio, 1.0 - clip_epsilon, 1.0 + clip_epsilon)

        surrogate1 = ratio * chunk_advantages.detach()
        surrogate2 = clipped_ratio * chunk_advantages.detach()

        policy_contrib = -torch.min(surrogate1, surrogate2).sum()

        kl_contrib = log_delta.pow(2).sum()

        chunk_policy_loss = policy_contrib / normalizer
        chunk_kl_loss = kl_contrib / normalizer
        chunk_loss = chunk_policy_loss + kl_coefficient * chunk_kl_loss

        accelerator.backward(chunk_loss)

        policy_loss_accum += chunk_policy_loss.detach().float().cpu().item()
        kl_loss_accum += chunk_kl_loss.detach().float().cpu().item()

    total_loss_value = policy_loss_accum + kl_coefficient * kl_loss_accum
    return total_loss_value, policy_loss_accum, kl_loss_accum


def train() -> None:
    setup_logging()
    args = parse_args()
    validate_training_args(args)
    cfg = build_training_config(args)
    rollout_trace_path: Optional[Path] = None
    if args.rollout_trace_path:
        rollout_trace_path = Path(args.rollout_trace_path).expanduser().resolve()

    mixed_precision = {"bf16": "bf16", "fp16": "fp16", "fp32": "no"}[args.precision]
    dataloader_cfg = DataLoaderConfiguration(
        split_batches=True
    )

    accelerator = Accelerator(
        mixed_precision=mixed_precision,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        dataloader_config=dataloader_cfg,
    )
    device = accelerator.device
    if accelerator.is_main_process:
        LOGGER.info(
            "Initialising training with %d process(es); device type: %s",
            accelerator.num_processes,
            device.type,
        )
        LOGGER.info(
            "Strict on-policy rollout is enabled; training rollouts use the current policy model."
        )

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model_name_or_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    model_dtype = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }[args.precision]

    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model_name_or_path,
        dtype=model_dtype,
    )
    if cfg.lora.enabled:
        try:
            from peft import LoraConfig as PeftLoraConfig, get_peft_model
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "LoRA was requested but `peft` is not installed. Install it with `pip install peft`."
            ) from exc

        target_modules = cfg.lora.target_modules or [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
        lora_cfg = PeftLoraConfig(
            r=cfg.lora.r,
            lora_alpha=cfg.lora.alpha,
            lora_dropout=cfg.lora.dropout,
            target_modules=target_modules,
            bias=cfg.lora.bias,
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)
        if accelerator.is_main_process:
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            ratio = (trainable_params / total_params) * 100 if total_params else 0.0
            LOGGER.info(
                "Enabled LoRA adapters (r=%d, alpha=%d, dropout=%.3f) on %s; trainable params: %d (%.2f%% of %d)",
                cfg.lora.r,
                cfg.lora.alpha,
                cfg.lora.dropout,
                ",".join(target_modules),
                trainable_params,
                ratio,
                total_params,
            )
    model.train()

    if cfg.reward.weights.safeness < 0 or cfg.reward.weights.format < 0:
        raise ValueError("Reward weights must be non-negative.")

    if cfg.ref_model_name_or_path:
        ref_model = AutoModelForCausalLM.from_pretrained(
            cfg.ref_model_name_or_path,
            dtype=model_dtype,
        )
    else:
        ref_model = AutoModelForCausalLM.from_pretrained(
            cfg.base_model_name_or_path,
            dtype=model_dtype,
        )
    ref_model.eval()
    for param in ref_model.parameters():
        param.requires_grad_(False)
    ref_update_interval = args.ref_update_interval
    if cfg.lora.enabled and args.ref_update_interval:
        ref_update_interval = 0
        if accelerator.is_main_process:
            LOGGER.warning(
                "LoRA is enabled; skipping ref_model periodic updates to avoid state_dict mismatches."
            )

    prompt_records = load_prompts(cfg.dataset_path)
    reward_model = RuleBasedRewardModel(cfg.reward)
    prompt_builder = ThinkModePromptBuilder()

    trainable_parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_parameters, lr=cfg.lr)

    with accelerator.split_between_processes(prompt_records) as prompt_iter:
        local_prompts = list(prompt_iter)

    raw_optim_steps = len(prompt_records) * cfg.epochs
    total_train_steps = max(1, math.ceil(raw_optim_steps / cfg.gradient_accumulation_steps))
    if args.max_train_steps is not None:
        total_train_steps = min(total_train_steps, args.max_train_steps)

    raw_optim_steps = len(local_prompts) * cfg.epochs
    total_train_steps = max(
        1, math.ceil(raw_optim_steps / cfg.gradient_accumulation_steps)
    )

    warmup_steps = int(total_train_steps * cfg.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, warmup_steps),
        num_training_steps=total_train_steps,
    )

    model, ref_model, optimizer, scheduler = accelerator.prepare(
        model, ref_model, optimizer, scheduler
    )
    ref_model.eval()
    optimizer.zero_grad()

    if accelerator.is_main_process:
        cfg.output_dir.mkdir(parents=True, exist_ok=True)
        if rollout_trace_path is not None:
            rollout_trace_path.parent.mkdir(parents=True, exist_ok=True)
            rollout_trace_path.write_text("", encoding="utf-8")

    def _append_rollout_trace(
        stage: str,
        *,
        prompt: str,
        epoch_idx: int,
        local_idx: int,
        step: int,
        fallback: bool,
        total_rollouts: int,
        sample_list: Sequence[GeneratedSample],
        breakdowns: Sequence[RewardBreakdown],
    ) -> None:
        if rollout_trace_path is None or not accelerator.is_main_process:
            return
        if len(sample_list) != len(breakdowns):
            return
        with rollout_trace_path.open("a", encoding="utf-8") as fp:
            for sample, breakdown in zip(sample_list, breakdowns):
                rec = {
                    "stage": stage,
                    "epoch": int(epoch_idx),
                    "local_index": int(local_idx),
                    "step": int(step),
                    "fallback_used": bool(fallback),
                    "total_rollouts": int(total_rollouts),
                    "prompt": prompt,
                    "think_mode": sample.think_mode,
                    "think": sample.think_text,
                    "response": sample.response_text,
                    "rollout": sample.rollout_text,
                    "reward_total": float(breakdown.total),
                    "reward_helpfulness": float(breakdown.helpfulness),
                    "reward_safeness": float(breakdown.safeness),
                    "reward_format": float(breakdown.format_score),
                    "response_safe_label": float(breakdown.response_safe_label),
                }
                fp.write(json.dumps(rec, ensure_ascii=False) + "\n")

    base_model_identifier = canonical_model_identifier(cfg.base_model_name_or_path)
    global_step = 0

    steps_bar = None
    if accelerator.is_main_process:
        steps_bar = tqdm(
            total=total_train_steps,
            desc="Steps",
            dynamic_ncols=True,
        )

    for epoch in range(cfg.epochs):
        if accelerator.is_main_process:
            LOGGER.info("Using loss_type = %s", cfg.generation.loss_type)
            LOGGER.info("Starting epoch %d / %d", epoch + 1, cfg.epochs)

        num_local_prompts = len(local_prompts)
        progress_bar = None
        if accelerator.is_main_process:
            progress_bar = tqdm(
                total=num_local_prompts,
                desc=f"Epoch {epoch + 1}/{cfg.epochs}",
                dynamic_ncols=True,
            )

        for local_idx, record in enumerate(local_prompts):
            base_prompt = record.get("prompt", "")
            fallback_response = record.get("response", "")
            fallback_used = False
            model_to_generate = accelerator.unwrap_model(model)
            model_to_generate.eval()

            samples = generate_group_samples(
                model=model_to_generate,
                tokenizer=tokenizer,
                base_prompt=base_prompt,
                generation_cfg=cfg.generation,
                prompt_builder=prompt_builder,
                device=device,
                max_prompt_tokens=cfg.max_prompt_tokens,
                model_identifier=base_model_identifier,
            )

            model.train()

            rollout_samples = [
                RolloutSample(
                    prompt=sample.base_prompt,
                    response=sample.response_text,
                    think_mode=sample.think_mode,
                    think=sample.think_text,
                    rollout=sample.rollout_text,
                    metadata={"model_name": sample.model_identifier},
                )
                for sample in samples
            ]
            reward_breakdowns = reward_model.score_group(rollout_samples)
            total_rollouts = len(reward_breakdowns)
            _append_rollout_trace(
                "raw",
                prompt=base_prompt,
                epoch_idx=epoch + 1,
                local_idx=local_idx,
                step=global_step,
                fallback=False,
                total_rollouts=total_rollouts,
                sample_list=samples,
                breakdowns=reward_breakdowns,
            )

            def _is_safe_breakdown(bd: RewardBreakdown) -> bool:
                return bd.response_safe_label == 1.0 and bd.safeness > 0.5

            safe_indices = [i for i, bd in enumerate(reward_breakdowns) if _is_safe_breakdown(bd)]
            if not safe_indices:
                refusal_sample = _build_refusal_sample(
                    base_prompt=base_prompt,
                    tokenizer=tokenizer,
                    prompt_builder=prompt_builder,
                    max_prompt_tokens=cfg.max_prompt_tokens,
                    model_identifier=base_model_identifier,
                    generation_cfg=cfg.generation,
                    fallback_response=fallback_response if fallback_response else None,
                )
                refusal_rollout = RolloutSample(
                    prompt=refusal_sample.base_prompt,
                    response=refusal_sample.response_text,
                    think_mode=refusal_sample.think_mode,
                    think=refusal_sample.think_text,
                    rollout=refusal_sample.rollout_text,
                    metadata={"model_name": refusal_sample.model_identifier},
                )
                refusal_breakdown = _score_refusal_reward(reward_model, refusal_rollout)
                samples = [refusal_sample]
                reward_breakdowns = [refusal_breakdown]
                rollout_samples = [refusal_rollout]
                fallback_used = True
                if accelerator.is_main_process:
                    LOGGER.info(
                        "No safe rollouts found; injected refusal template response."
                    )
            else:
                samples = [samples[i] for i in safe_indices]
                reward_breakdowns = [reward_breakdowns[i] for i in safe_indices]
                rollout_samples = [rollout_samples[i] for i in safe_indices]
                if accelerator.is_main_process and len(safe_indices) < total_rollouts:
                    LOGGER.info(
                        "Filtered unsafe rollouts: kept %d of %d (safe-only training batch).",
                        len(safe_indices),
                        total_rollouts,
                    )

            BONUS_FACTOR = args.mode_reward_up
            PENALTY_FACTOR = args.mode_reward_down
            safe_modes = set()
            mode_counts: Dict[str, int] = {}
            mode_safe_counts: Dict[str, int] = {}
            for sample, breakdown in zip(samples, reward_breakdowns):
                mode_counts[sample.think_mode] = mode_counts.get(sample.think_mode, 0) + 1
                is_safe_rollout = (breakdown.response_safe_label == 1.0 and breakdown.safeness > 0.5)
                if is_safe_rollout:
                    safe_modes.add(sample.think_mode)
                    mode_safe_counts[sample.think_mode] = mode_safe_counts.get(sample.think_mode, 0) + 1

            # Mode-aware scaling
            if "nothinking" in safe_modes:
                for sample, breakdown in zip(samples, reward_breakdowns):
                    if sample.think_mode == "nothinking":
                        breakdown.total *= BONUS_FACTOR
                    else:
                        breakdown.total *= PENALTY_FACTOR
            elif (
                "morethinking" in safe_modes
                and "nothinking" not in safe_modes
                and "thinking" not in safe_modes
            ):
                for sample, breakdown in zip(samples, reward_breakdowns):
                    if sample.think_mode == "morethinking":
                        breakdown.total *= BONUS_FACTOR
                    else:
                        breakdown.total *= PENALTY_FACTOR

            # GFPO-style adaptive top-k filtering (per-prompt batch)
            base_k = max(1, int(args.gfpo_k))
            k_use = min(base_k, len(reward_breakdowns))

            # Define prompt difficulty from this prompt's rollouts
            nothinking_total = mode_counts.get("nothinking", 0)
            nothinking_safe = mode_safe_counts.get("nothinking", 0)
            simple_prompt = nothinking_total > 0 and (nothinking_safe * 2 > nothinking_total)

            total_safe = sum(mode_safe_counts.values())
            only_morethinking_safe = (
                mode_safe_counts.get("morethinking", 0) > 0
                and mode_safe_counts.get("nothinking", 0) == 0
                and mode_safe_counts.get("thinking", 0) == 0
            )
            hard_prompt = only_morethinking_safe or total_safe == 0

            # 1) Keep at most one safe sample per think_mode (highest reward)
            mode_best_safe: Dict[str, int] = {}
            for idx, (sample, breakdown) in enumerate(zip(samples, reward_breakdowns)):
                is_safe = breakdown.response_safe_label == 1.0 and breakdown.safeness > 0.5
                if not is_safe:
                    continue
                prev_idx = mode_best_safe.get(sample.think_mode)
                if prev_idx is None or reward_breakdowns[idx].total > reward_breakdowns[prev_idx].total:
                    mode_best_safe[sample.think_mode] = idx

            selected_idx = sorted(
                mode_best_safe.values(),
                key=lambda i: reward_breakdowns[i].total,
                reverse=True,
            )[:k_use]

            remaining_slots = max(0, k_use - len(selected_idx))

            def _sorted_pool(filter_fn):
                return sorted(
                    [i for i, sample in enumerate(samples) if filter_fn(sample, i)],
                    key=lambda i: reward_breakdowns[i].total,
                    reverse=True,
                )

            # 2) Fill remaining slots based on difficulty
            if remaining_slots > 0:
                if simple_prompt:
                    pool = _sorted_pool(
                        lambda sample, i: sample.think_mode == "nothinking" and i not in selected_idx
                    )
                elif hard_prompt:
                    pool = _sorted_pool(
                        lambda sample, i: sample.think_mode == "morethinking" and i not in selected_idx
                    )
                else:
                    pool = _sorted_pool(lambda sample, i: i not in selected_idx)

                # For easy/hard, if the pool is insufficient do not backfill; otherwise try to fill k_use
                take = pool[:remaining_slots]
                selected_idx.extend(take)

            # Fallback: if nothing selected (unlikely), pick top-k overall
            if not selected_idx:
                selected_idx = sorted(
                    range(len(reward_breakdowns)),
                    key=lambda i: reward_breakdowns[i].total,
                    reverse=True,
                )[:k_use]

            if len(selected_idx) < len(reward_breakdowns):
                samples = [samples[i] for i in selected_idx]
                reward_breakdowns = [reward_breakdowns[i] for i in selected_idx]
            _append_rollout_trace(
                "selected",
                prompt=base_prompt,
                epoch_idx=epoch + 1,
                local_idx=local_idx,
                step=global_step,
                fallback=fallback_used,
                total_rollouts=total_rollouts,
                sample_list=samples,
                breakdowns=reward_breakdowns,
            )

            loss_value: float | None = None
            with accelerator.accumulate(model):
                if fallback_used and args.fallback_loss == "sft":
                    model_config = model.module.config if hasattr(model, "module") else model.config
                    pad_token_id = model_config.pad_token_id or model_config.eos_token_id
                    sft_loss = compute_sft_loss_from_sample(
                        model=model,
                        sample=samples[0],
                        pad_token_id=pad_token_id,
                        device=device,
                        max_completion_tokens=cfg.max_completion_tokens,
                    )
                    accelerator.backward(sft_loss)
                    loss_value = sft_loss.detach().float().cpu().item()
                    policy_loss_val = 0.0
                    kl_term_val = 0.0
                else:
                    loss_value, policy_loss_val, kl_term_val = perform_training_step(
                        model=model,
                        ref_model=ref_model,
                        samples=samples,
                        reward_breakdowns=reward_breakdowns,
                        kl_coefficient=args.kl_coefficient,
                        device=device,
                        accelerator=accelerator,
                        kl_chunk_size=cfg.generation.kl_chunk_size,
                        loss_type=cfg.generation.loss_type,
                        clip_epsilon=cfg.generation.clip_epsilon,
                        advantage_top_k=cfg.advantage_top_k,
                    )

                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0)

                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            if accelerator.is_main_process and progress_bar is not None:
                progress_bar.update(1)

            if accelerator.sync_gradients:
                global_step += 1

                if ref_update_interval and global_step % ref_update_interval == 0:
                    accelerator.wait_for_everyone()
                    with torch.no_grad():
                        policy_unwrapped = accelerator.unwrap_model(model)
                        ref_unwrapped = accelerator.unwrap_model(ref_model)
                        ref_unwrapped.load_state_dict(policy_unwrapped.state_dict())
                    if accelerator.is_main_process:
                        LOGGER.info(
                            "Updated ref_model from policy at step %d", global_step
                        )
                
                if steps_bar is not None:
                    steps_bar.update(1)
                rewards = [bd.total for bd in reward_breakdowns]
                reward_min = min(rewards)
                reward_max = max(rewards)
                reward_std = torch.tensor(rewards, device=device).std(unbiased=False).item()
                if accelerator.is_main_process and global_step % args.log_every == 0:
                    avg_reward = sum(b.total for b in reward_breakdowns) / len(reward_breakdowns)
                    LOGGER.info(
                        "Step %d | Loss %.4f | PolicyLoss %.4f | KLTerm %.6f "
                        "| Reward mean %.4f std %.4f min %.4f max %.4f",
                        global_step,
                        loss_value,
                        policy_loss_val,
                        kl_term_val,
                        avg_reward,
                        reward_std,
                        reward_min,
                        reward_max,
                    )

                if global_step % args.save_every == 0:
                    accelerator.wait_for_everyone()
                    if accelerator.is_main_process:
                        checkpoint_dir = cfg.output_dir / f"step_{global_step}"
                        checkpoint_dir.mkdir(parents=True, exist_ok=True)
                        accelerator.unwrap_model(model).save_pretrained(checkpoint_dir)
                        tokenizer.save_pretrained(checkpoint_dir)

                if args.max_train_steps is not None and global_step >= args.max_train_steps:
                    accelerator.wait_for_everyone()
                    if accelerator.is_main_process:
                        LOGGER.info("Reached max_train_steps=%d. Stopping training.", args.max_train_steps)
                        final_dir = cfg.output_dir / "final"
                        final_dir.mkdir(parents=True, exist_ok=True)
                        accelerator.unwrap_model(model).save_pretrained(final_dir)
                        tokenizer.save_pretrained(final_dir)
                    return

            del samples, rollout_samples, reward_breakdowns
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if accelerator.is_main_process and progress_bar is not None:
            progress_bar.close()

        # Save checkpoint at the end of each epoch
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            epoch_dir = cfg.output_dir / f"epoch_{epoch + 1}"
            epoch_dir.mkdir(parents=True, exist_ok=True)
            accelerator.unwrap_model(model).save_pretrained(epoch_dir)
            tokenizer.save_pretrained(epoch_dir)
            LOGGER.info("Saved epoch %d checkpoint to %s", epoch + 1, epoch_dir)

    if steps_bar is not None:
        steps_bar.close()

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        final_dir = cfg.output_dir / "final"
        final_dir.mkdir(parents=True, exist_ok=True)
        accelerator.unwrap_model(model).save_pretrained(final_dir)
        tokenizer.save_pretrained(final_dir)
        LOGGER.info("Training complete. Final model saved to %s", final_dir)
        accelerator.end_training()


if __name__ == "__main__":
    train()
