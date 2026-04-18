# SafeAdapt -> LlamaFactory Migration Blueprint

## Goal

Migrate SafeAdapt onto LlamaFactory infrastructure without changing the paper algorithm.

The rule is:

- Reuse LlamaFactory for model loading, LoRA/QLoRA, distributed training, precision, checkpointing, export, and YAML configuration.
- Keep SafeAdapt-specific control flow as custom code.

## Non-Negotiable Algorithm Invariants

The following behaviors must remain unchanged to claim a strict SafeAdapt implementation:

1. Rollout generation is strictly on-policy.
2. For each prompt, generate multiple rollouts across `nothinking`, `thinking`, and `morethinking`.
3. `think` and `response` are scored separately for safety.
4. Unsafe rollouts are filtered out before policy update.
5. If no safe rollout survives, inject the refusal fallback.
6. Apply mode-aware reward scaling.
7. Apply GFPO-style per-group top-k selection.
8. Compute GRPO loss against a frozen reference policy.

Because of item 1, training must not use a separately initialised vLLM rollout engine unless weights are synchronised every update. In this repository, training now disables vLLM and always samples from the live policy model.

## Recommended Architecture

Split the current `Train/train_grpo.py` into five layers inside a future LlamaFactory fork:

1. `src/llamafactory/train/safeadapt/workflow.py`
   - Registers `stage: safeadapt`
   - Parses YAML/CLI config
   - Builds tokenizer, policy, reference model, optimizer, scheduler

2. `src/llamafactory/train/safeadapt/rollout.py`
   - `ThinkModePromptBuilder`
   - `nothinking` / `thinking` / `morethinking`
   - Batch rollout generation using the current policy model
   - Think parsing and rollout trace formatting

3. `src/llamafactory/train/safeadapt/reward.py`
   - `RolloutSample`
   - `RewardBreakdown`
   - `RuleBasedRewardModel`
   - classifier / indicator-vector safety scoring

4. `src/llamafactory/train/safeadapt/selector.py`
   - safe-only filtering
   - refusal fallback injection
   - mode-aware reward up/down weighting
   - GFPO selection logic

5. `src/llamafactory/train/safeadapt/trainer.py`
   - GRPO objective
   - KL term and chunking
   - advantage normalisation
   - optimizer step and logging

## Current File Mapping

Map the current repository code into the future structure as follows:

- `Train/thinking_modes.py`
  -> `safeadapt/rollout.py`

- `Train/reward_model.py`
  -> `safeadapt/reward.py`

- `Train/train_grpo.py`
  -> split across `workflow.py`, `rollout.py`, `selector.py`, `trainer.py`

- `Train/config.py`
  -> LlamaFactory stage-specific config dataclass / argument group

## LlamaFactory Components To Reuse

These parts should be reused rather than reimplemented:

- model / tokenizer loading
- template handling
- LoRA / QLoRA adapters
- bf16 / fp16 / gradient checkpointing
- FlashAttention-2 / Liger / Unsloth when available
- distributed launch and accelerator strategy
- checkpoint save / export / merge
- YAML config plumbing

## SafeAdapt Components To Keep Custom

These parts are the paper logic and should stay custom:

- multi-think rollout control flow
- response-safety and think-safety joint reward
- safe-only filtering
- fallback refusal path
- mode-aware reward scaling
- GFPO-style per-prompt selection
- GRPO update loop

## Training Backend Policy

Use the following policy for rollout backends:

- Training:
  - backend must be the live HF policy model
  - no vLLM
  - reason: strict on-policy

- Evaluation / generation:
  - backend may be `hf` or `vllm`
  - reason: no policy update occurs, so off-policy concerns do not apply

## Config Migration

Current training arguments should become a `safeadapt` YAML block in LlamaFactory:

- rollout:
  - `think_modes`
  - `samples_per_mode`
  - `generation_batch_size`
  - `more_thinking_rounds`
  - `max_think_tokens`
  - `temperature`
  - `top_p`
  - `top_k`
  - `repetition_penalty`

- reward:
  - `use_vector_indicator`
  - `indicator_vector_dir`
  - `weights.safeness`
  - `weights.format`

- selector:
  - `mode_reward_up`
  - `mode_reward_down`
  - `gfpo_k`

- loss:
  - `loss_type`
  - `clip_epsilon`
  - `kl_coefficient`
  - `advantage_top_k`
  - `fallback_loss`

## Ref Model Memory Strategy

To reduce memory while preserving the algorithm:

1. Prefer LoRA or QLoRA for the policy model.
2. Keep a frozen reference model.
3. If implementing adapter-aware reference logits later, use the same base weights with adapters disabled for the reference path.

Item 3 is an engineering optimisation and should be verified carefully before replacing the explicit frozen reference model.

## Migration Milestones

### Milestone 1

Refactor the current standalone training code into local modules:

- `rollout.py`
- `reward.py`
- `selector.py`
- `trainer.py`

Do this before touching LlamaFactory internals.

### Milestone 2

Fork LlamaFactory and add `stage: safeadapt`.

Reuse its:

- model setup
- adapter setup
- distributed runtime
- checkpoint save/export

### Milestone 3

Port the local SafeAdapt modules into the custom stage.

### Milestone 4

Validate parity against the standalone implementation:

- rollout traces
- selected sample distributions by think mode
- fallback rate
- reward statistics
- benchmark results

## Acceptance Criteria

The migration is acceptable only if:

1. Training rollouts are strictly on-policy.
2. Rollout traces before and after migration are behaviourally consistent.
3. Safety benchmark deltas are within expected variance.
4. The only major differences are infrastructure-level improvements such as lower VRAM and better throughput.
