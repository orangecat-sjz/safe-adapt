from __future__ import annotations

from typing import List, Sequence

from accelerate import Accelerator
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from .reward import RewardBreakdown
from .rollout import GeneratedSample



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
            chunk_samples,
            pad_token_id,
            device,
        )

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits[:, :-1, :]
        logprob_sum = compute_logprob_sums(logits, input_ids, prompt_lengths, completion_lengths_chunk)

        with torch.no_grad():
            if ref_model is not None:
                ref_outputs = ref_model(input_ids=input_ids, attention_mask=attention_mask)
                ref_logits = ref_outputs.logits[:, :-1, :]
                ref_logprob_sum = compute_logprob_sums(
                    ref_logits,
                    input_ids,
                    prompt_lengths,
                    completion_lengths_chunk,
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
