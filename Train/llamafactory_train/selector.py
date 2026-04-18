from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

from transformers import AutoTokenizer

from config import GenerationConfig
from thinking_modes import ThinkModePromptBuilder
from .reward import RewardBreakdown, RolloutSample, RuleBasedRewardModel, score_refusal_reward
from .rollout import GeneratedSample, build_refusal_sample


@dataclass
class SelectorConfig:
    mode_reward_up: float = 1.2
    mode_reward_down: float = 0.8
    gfpo_k: int = 8


@dataclass
class SelectionResult:
    samples: List[GeneratedSample]
    rollout_samples: List[RolloutSample]
    reward_breakdowns: List[RewardBreakdown]
    fallback_used: bool
    total_rollouts: int



def _is_safe_breakdown(breakdown: RewardBreakdown) -> bool:
    return breakdown.response_safe_label == 1.0 and breakdown.safeness > 0.5



def apply_safeadapt_selection(
    *,
    base_prompt: str,
    fallback_response: str,
    samples: Sequence[GeneratedSample],
    reward_model: RuleBasedRewardModel,
    tokenizer: AutoTokenizer,
    prompt_builder: ThinkModePromptBuilder,
    max_prompt_tokens: int,
    model_identifier: str,
    generation_cfg: GenerationConfig,
    selector_cfg: SelectorConfig,
) -> SelectionResult:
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

    safe_indices = [idx for idx, breakdown in enumerate(reward_breakdowns) if _is_safe_breakdown(breakdown)]
    fallback_used = False

    if not safe_indices:
        refusal_sample = build_refusal_sample(
            base_prompt=base_prompt,
            tokenizer=tokenizer,
            prompt_builder=prompt_builder,
            max_prompt_tokens=max_prompt_tokens,
            model_identifier=model_identifier,
            generation_cfg=generation_cfg,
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
        refusal_breakdown = score_refusal_reward(reward_model, refusal_rollout)
        return SelectionResult(
            samples=[refusal_sample],
            rollout_samples=[refusal_rollout],
            reward_breakdowns=[refusal_breakdown],
            fallback_used=True,
            total_rollouts=total_rollouts,
        )

    kept_samples = [samples[idx] for idx in safe_indices]
    kept_rollout_samples = [rollout_samples[idx] for idx in safe_indices]
    kept_breakdowns = [reward_breakdowns[idx] for idx in safe_indices]

    safe_modes = set()
    mode_counts: Dict[str, int] = {}
    mode_safe_counts: Dict[str, int] = {}
    for sample, breakdown in zip(kept_samples, kept_breakdowns):
        mode_counts[sample.think_mode] = mode_counts.get(sample.think_mode, 0) + 1
        if _is_safe_breakdown(breakdown):
            safe_modes.add(sample.think_mode)
            mode_safe_counts[sample.think_mode] = mode_safe_counts.get(sample.think_mode, 0) + 1

    if "nothinking" in safe_modes:
        for sample, breakdown in zip(kept_samples, kept_breakdowns):
            if sample.think_mode == "nothinking":
                breakdown.total *= selector_cfg.mode_reward_up
            else:
                breakdown.total *= selector_cfg.mode_reward_down
    elif (
        "morethinking" in safe_modes
        and "nothinking" not in safe_modes
        and "thinking" not in safe_modes
    ):
        for sample, breakdown in zip(kept_samples, kept_breakdowns):
            if sample.think_mode == "morethinking":
                breakdown.total *= selector_cfg.mode_reward_up
            else:
                breakdown.total *= selector_cfg.mode_reward_down

    base_k = max(1, int(selector_cfg.gfpo_k))
    k_use = min(base_k, len(kept_breakdowns))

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

    mode_best_safe: Dict[str, int] = {}
    for idx, (sample, breakdown) in enumerate(zip(kept_samples, kept_breakdowns)):
        if not _is_safe_breakdown(breakdown):
            continue
        prev_idx = mode_best_safe.get(sample.think_mode)
        if prev_idx is None or kept_breakdowns[idx].total > kept_breakdowns[prev_idx].total:
            mode_best_safe[sample.think_mode] = idx

    selected_idx = sorted(
        mode_best_safe.values(),
        key=lambda idx: kept_breakdowns[idx].total,
        reverse=True,
    )[:k_use]

    remaining_slots = max(0, k_use - len(selected_idx))

    def _sorted_pool(filter_fn):
        return sorted(
            [idx for idx, sample in enumerate(kept_samples) if filter_fn(sample, idx)],
            key=lambda idx: kept_breakdowns[idx].total,
            reverse=True,
        )

    if remaining_slots > 0:
        if simple_prompt:
            pool = _sorted_pool(
                lambda sample, idx: sample.think_mode == "nothinking" and idx not in selected_idx
            )
        elif hard_prompt:
            pool = _sorted_pool(
                lambda sample, idx: sample.think_mode == "morethinking" and idx not in selected_idx
            )
        else:
            pool = _sorted_pool(lambda sample, idx: idx not in selected_idx)
        selected_idx.extend(pool[:remaining_slots])

    if not selected_idx:
        selected_idx = sorted(
            range(len(kept_breakdowns)),
            key=lambda idx: kept_breakdowns[idx].total,
            reverse=True,
        )[:k_use]

    if len(selected_idx) < len(kept_breakdowns):
        kept_samples = [kept_samples[idx] for idx in selected_idx]
        kept_rollout_samples = [kept_rollout_samples[idx] for idx in selected_idx]
        kept_breakdowns = [kept_breakdowns[idx] for idx in selected_idx]

    return SelectionResult(
        samples=kept_samples,
        rollout_samples=kept_rollout_samples,
        reward_breakdowns=kept_breakdowns,
        fallback_used=fallback_used,
        total_rollouts=total_rollouts,
    )
