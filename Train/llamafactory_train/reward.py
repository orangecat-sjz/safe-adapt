from __future__ import annotations

from reward_model import RewardBreakdown, RolloutSample, RuleBasedRewardModel

__all__ = [
    "RewardBreakdown",
    "RolloutSample",
    "RuleBasedRewardModel",
    "score_refusal_reward",
]


def score_refusal_reward(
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
