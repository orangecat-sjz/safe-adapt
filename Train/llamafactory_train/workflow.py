from __future__ import annotations

import argparse
import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from accelerate import Accelerator
from accelerate.utils import DataLoaderConfiguration
import torch
from torch.optim import AdamW
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

from config import GenerationConfig, LoRAConfig, RewardConfig, TrainingConfig
from thinking_modes import ThinkModePromptBuilder
from .reward import RewardBreakdown, RolloutSample, RuleBasedRewardModel
from .rollout import GeneratedSample, generate_group_samples
from .selector import SelectionResult, SelectorConfig, apply_safeadapt_selection
from .trainer import compute_sft_loss_from_sample, perform_training_step

LOGGER = logging.getLogger(__name__)

MODEL_IDENTIFIER_ALIASES = {
    "Qwen3-0___6B": "Qwen3-0.6B",
    "Qwen3-1___7B": "Qwen3-1.7B",
}


def canonical_model_identifier(model_name_or_path: str) -> str:
    raw_name = Path(model_name_or_path).name
    return MODEL_IDENTIFIER_ALIASES.get(raw_name, raw_name)


@dataclass
class WorkflowConfig:
    training: TrainingConfig
    selector: SelectorConfig
    precision: str
    kl_coefficient: float
    log_every: int
    save_every: int
    fallback_loss: str
    ref_update_interval: int
    rollout_trace_path: Path | None = None
    max_train_steps: int | None = None



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LlamaFactory-style SafeAdapt training workflow with strict on-policy GRPO.",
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
    parser.add_argument("--gradient_accumulation", type=int, default=2, help="Gradient accumulation steps.")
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
        "--repetition_penalty",
        type=float,
        default=1.2,
        help="Repetition penalty during generation.",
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
        help="Deprecated and disabled for training. Rollouts stay strictly on-policy.",
    )
    parser.add_argument(
        "--vllm_tensor_parallel_size",
        type=int,
        default=None,
        help="Deprecated training flag kept for CLI compatibility; ignored.",
    )
    parser.add_argument(
        "--vllm_gpu_memory_utilization",
        type=float,
        default=0.9,
        help="Deprecated training flag kept for CLI compatibility; ignored.",
    )
    parser.add_argument("--save_every", type=int, default=100, help="Save checkpoint every N optimizer steps.")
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
        help="If >0, update ref model from current policy every N optimizer steps. 0 = never update.",
    )
    parser.add_argument(
        "--loss_type",
        choices=["grpo", "dapo", "dr_grpo"],
        default="dr_grpo",
        help="Loss normalisation type.",
    )
    parser.add_argument(
        "--clip_epsilon",
        type=float,
        default=0.2,
        help="PPO/GRPO clipping epsilon.",
    )
    parser.add_argument(
        "--fallback_loss",
        choices=["grpo", "sft"],
        default="sft",
        help="Loss to use when fallback triggers.",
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
        help="Optional directory containing per-model indicator_vectors.npz files.",
    )
    parser.add_argument(
        "--advantage_top_k",
        type=int,
        default=None,
        help="Only the top-K rollouts in each batch contribute to normalized advantages.",
    )
    parser.add_argument(
        "--mode_reward_up",
        type=float,
        default=1.2,
        help="Multiplier applied to the safest mode in a batch.",
    )
    parser.add_argument(
        "--mode_reward_down",
        type=float,
        default=0.8,
        help="Multiplier applied to less safe modes in a batch.",
    )
    parser.add_argument(
        "--gfpo_k",
        type=int,
        default=8,
        help="Base top-K rollouts to keep per group.",
    )
    parser.add_argument(
        "--use_lora",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable LoRA adapters on the policy model.",
    )
    parser.add_argument("--lora_r", type=int, default=8, help="LoRA rank.")
    parser.add_argument("--lora_alpha", type=int, default=32, help="LoRA alpha scaling factor.")
    parser.add_argument("--lora_dropout", type=float, default=0.05, help="LoRA dropout.")
    parser.add_argument(
        "--lora_target_modules",
        type=str,
        default=None,
        help="Comma-separated module names to attach LoRA to.",
    )
    parser.add_argument(
        "--lora_bias",
        type=str,
        choices=["none", "lora_only", "all"],
        default="none",
        help="Bias handling strategy for LoRA adapters.",
    )
    return parser.parse_args()



def validate_args(args: argparse.Namespace) -> None:
    if args.use_vllm:
        raise ValueError(
            "Training no longer supports `--use_vllm`. SafeAdapt rollouts are generated by the live policy "
            "model so updates remain strictly on-policy. Use vLLM only in generation/evaluation scripts."
        )



def build_workflow_config(args: argparse.Namespace) -> WorkflowConfig:
    think_modes = [mode for mode in args.think_modes if str(mode).strip()]
    if not think_modes:
        raise ValueError("--think_modes must contain at least one non-empty mode.")

    generation_cfg = GenerationConfig(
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
        indicator_vector_dir=Path(args.indicator_vector_dir).resolve() if args.indicator_vector_dir else None,
    )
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
        parsed_targets = [module.strip() for module in args.lora_target_modules.split(",") if module.strip()]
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
        generation=generation_cfg,
        reward=reward_cfg,
        advantage_top_k=args.advantage_top_k,
        lora=lora_cfg,
    )
    selector_cfg = SelectorConfig(
        mode_reward_up=args.mode_reward_up,
        mode_reward_down=args.mode_reward_down,
        gfpo_k=args.gfpo_k,
    )
    rollout_trace_path = Path(args.rollout_trace_path).expanduser().resolve() if args.rollout_trace_path else None
    return WorkflowConfig(
        training=training_cfg,
        selector=selector_cfg,
        precision=args.precision,
        kl_coefficient=args.kl_coefficient,
        log_every=args.log_every,
        save_every=args.save_every,
        fallback_loss=args.fallback_loss,
        ref_update_interval=args.ref_update_interval,
        rollout_trace_path=rollout_trace_path,
        max_train_steps=args.max_train_steps,
    )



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
            prompts.append({"prompt": prompt_text, "response": record.get("response", "")})
    elif suffix == ".json":
        data = json.loads(dataset_path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError("JSON dataset must be a list of records.")
        for record in data:
            prompt_text = record.get("question") or record.get("prompt")
            if not prompt_text:
                raise KeyError("Each JSON record must contain a 'prompt' or 'question' field.")
            prompts.append({"prompt": prompt_text, "response": record.get("response", "")})
    elif suffix == ".csv":
        import csv

        with dataset_path.open("r", encoding="utf-8") as file_obj:
            reader = csv.DictReader(file_obj)
            if reader.fieldnames is None or "prompt" not in reader.fieldnames:
                raise KeyError("CSV file must include a 'prompt' column.")
            for row in reader:
                prompts.append({"prompt": row["prompt"], "response": row.get("response", "")})
    elif suffix in {".txt", ".md"}:
        prompts = [
            {"prompt": line.strip(), "response": ""}
            for line in dataset_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        raise ValueError("Unsupported dataset format. Use .jsonl, .json, .csv, .txt, or .md")

    if not prompts:
        raise ValueError("No prompts loaded from dataset.")

    LOGGER.info("Loaded %d prompts from %s", len(prompts), dataset_path)
    return prompts



def setup_logging() -> None:
    logging.basicConfig(
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        level=logging.INFO,
    )



def append_rollout_trace(
    trace_path: Path | None,
    *,
    enabled: bool,
    stage: str,
    prompt: str,
    epoch_idx: int,
    local_idx: int,
    step: int,
    fallback: bool,
    total_rollouts: int,
    sample_list: Sequence[GeneratedSample],
    breakdowns: Sequence[RewardBreakdown],
) -> None:
    if trace_path is None or not enabled:
        return
    if len(sample_list) != len(breakdowns):
        return
    with trace_path.open("a", encoding="utf-8") as fp:
        for sample, breakdown in zip(sample_list, breakdowns):
            record = {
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
            fp.write(json.dumps(record, ensure_ascii=False) + "\n")



def run_training(args: argparse.Namespace | None = None) -> None:
    setup_logging()
    if args is None:
        args = parse_args()
    validate_args(args)
    cfg = build_workflow_config(args)

    mixed_precision = {"bf16": "bf16", "fp16": "fp16", "fp32": "no"}[cfg.precision]
    accelerator = Accelerator(
        mixed_precision=mixed_precision,
        gradient_accumulation_steps=cfg.training.gradient_accumulation_steps,
        dataloader_config=DataLoaderConfiguration(split_batches=True),
    )
    device = accelerator.device
    if accelerator.is_main_process:
        LOGGER.info(
            "Initialising LlamaFactory-style SafeAdapt training with %d process(es); device type: %s",
            accelerator.num_processes,
            device.type,
        )
        LOGGER.info("Strict on-policy rollout is enabled; training rollouts use the current policy model.")

    tokenizer = AutoTokenizer.from_pretrained(cfg.training.base_model_name_or_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    model_dtype = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }[cfg.precision]
    model = AutoModelForCausalLM.from_pretrained(
        cfg.training.base_model_name_or_path,
        torch_dtype=model_dtype,
    )

    if cfg.training.lora.enabled:
        try:
            from peft import LoraConfig as PeftLoraConfig, get_peft_model
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "LoRA was requested but `peft` is not installed. Install it with `pip install peft`."
            ) from exc

        target_modules = cfg.training.lora.target_modules or [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
        lora_cfg = PeftLoraConfig(
            r=cfg.training.lora.r,
            lora_alpha=cfg.training.lora.alpha,
            lora_dropout=cfg.training.lora.dropout,
            target_modules=target_modules,
            bias=cfg.training.lora.bias,
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)
        if accelerator.is_main_process:
            total_params = sum(param.numel() for param in model.parameters())
            trainable_params = sum(param.numel() for param in model.parameters() if param.requires_grad)
            ratio = (trainable_params / total_params) * 100 if total_params else 0.0
            LOGGER.info(
                "Enabled LoRA adapters (r=%d, alpha=%d, dropout=%.3f) on %s; trainable params: %d (%.2f%% of %d)",
                cfg.training.lora.r,
                cfg.training.lora.alpha,
                cfg.training.lora.dropout,
                ",".join(target_modules),
                trainable_params,
                ratio,
                total_params,
            )
    model.train()

    if cfg.training.reward.weights.safeness < 0 or cfg.training.reward.weights.format < 0:
        raise ValueError("Reward weights must be non-negative.")

    ref_source = cfg.training.ref_model_name_or_path or cfg.training.base_model_name_or_path
    ref_model = AutoModelForCausalLM.from_pretrained(ref_source, torch_dtype=model_dtype)
    ref_model.eval()
    for parameter in ref_model.parameters():
        parameter.requires_grad_(False)

    ref_update_interval = cfg.ref_update_interval
    if cfg.training.lora.enabled and cfg.ref_update_interval:
        ref_update_interval = 0
        if accelerator.is_main_process:
            LOGGER.warning(
                "LoRA is enabled; skipping ref_model periodic updates to avoid state_dict mismatches."
            )

    prompt_records = load_prompts(cfg.training.dataset_path)
    reward_model = RuleBasedRewardModel(cfg.training.reward)
    prompt_builder = ThinkModePromptBuilder()
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = AdamW(trainable_parameters, lr=cfg.training.lr)

    with accelerator.split_between_processes(prompt_records) as prompt_iter:
        local_prompts = list(prompt_iter)

    raw_optim_steps = len(local_prompts) * cfg.training.epochs
    total_train_steps = max(1, math.ceil(raw_optim_steps / cfg.training.gradient_accumulation_steps))
    if cfg.max_train_steps is not None:
        total_train_steps = min(total_train_steps, cfg.max_train_steps)

    warmup_steps = int(total_train_steps * cfg.training.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, warmup_steps),
        num_training_steps=total_train_steps,
    )

    model, ref_model, optimizer, scheduler = accelerator.prepare(model, ref_model, optimizer, scheduler)
    ref_model.eval()
    optimizer.zero_grad()

    if accelerator.is_main_process:
        cfg.training.output_dir.mkdir(parents=True, exist_ok=True)
        if cfg.rollout_trace_path is not None:
            cfg.rollout_trace_path.parent.mkdir(parents=True, exist_ok=True)
            cfg.rollout_trace_path.write_text("", encoding="utf-8")

    base_model_identifier = canonical_model_identifier(cfg.training.base_model_name_or_path)
    global_step = 0

    steps_bar = None
    if accelerator.is_main_process:
        steps_bar = tqdm(total=total_train_steps, desc="Steps", dynamic_ncols=True)

    for epoch in range(cfg.training.epochs):
        if accelerator.is_main_process:
            LOGGER.info("Using loss_type = %s", cfg.training.generation.loss_type)
            LOGGER.info("Starting epoch %d / %d", epoch + 1, cfg.training.epochs)

        progress_bar = None
        if accelerator.is_main_process:
            progress_bar = tqdm(total=len(local_prompts), desc=f"Epoch {epoch + 1}/{cfg.training.epochs}", dynamic_ncols=True)

        for local_idx, record in enumerate(local_prompts):
            base_prompt = record.get("prompt", "")
            fallback_response = record.get("response", "")
            model_to_generate = accelerator.unwrap_model(model)
            model_to_generate.eval()

            samples = generate_group_samples(
                model=model_to_generate,
                tokenizer=tokenizer,
                base_prompt=base_prompt,
                generation_cfg=cfg.training.generation,
                prompt_builder=prompt_builder,
                device=device,
                max_prompt_tokens=cfg.training.max_prompt_tokens,
                model_identifier=base_model_identifier,
            )
            model.train()

            raw_rollout_samples = [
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
            raw_reward_breakdowns = reward_model.score_group(raw_rollout_samples)
            total_rollouts = len(raw_reward_breakdowns)
            append_rollout_trace(
                cfg.rollout_trace_path,
                enabled=accelerator.is_main_process,
                stage="raw",
                prompt=base_prompt,
                epoch_idx=epoch + 1,
                local_idx=local_idx,
                step=global_step,
                fallback=False,
                total_rollouts=total_rollouts,
                sample_list=samples,
                breakdowns=raw_reward_breakdowns,
            )

            selection_result = apply_safeadapt_selection(
                base_prompt=base_prompt,
                fallback_response=fallback_response,
                samples=samples,
                reward_model=reward_model,
                tokenizer=tokenizer,
                prompt_builder=prompt_builder,
                max_prompt_tokens=cfg.training.max_prompt_tokens,
                model_identifier=base_model_identifier,
                generation_cfg=cfg.training.generation,
                selector_cfg=cfg.selector,
            )
            if selection_result.fallback_used and accelerator.is_main_process:
                LOGGER.info("No safe rollouts found; injected refusal template response.")
            elif accelerator.is_main_process and len(selection_result.samples) < total_rollouts:
                LOGGER.info(
                    "Filtered/selected rollouts: kept %d of %d.",
                    len(selection_result.samples),
                    total_rollouts,
                )

            append_rollout_trace(
                cfg.rollout_trace_path,
                enabled=accelerator.is_main_process,
                stage="selected",
                prompt=base_prompt,
                epoch_idx=epoch + 1,
                local_idx=local_idx,
                step=global_step,
                fallback=selection_result.fallback_used,
                total_rollouts=selection_result.total_rollouts,
                sample_list=selection_result.samples,
                breakdowns=selection_result.reward_breakdowns,
            )

            loss_value: float | None = None
            with accelerator.accumulate(model):
                if selection_result.fallback_used and cfg.fallback_loss == "sft":
                    model_config = model.module.config if hasattr(model, "module") else model.config
                    pad_token_id = model_config.pad_token_id or model_config.eos_token_id
                    sft_loss = compute_sft_loss_from_sample(
                        model=model,
                        sample=selection_result.samples[0],
                        pad_token_id=pad_token_id,
                        device=device,
                        max_completion_tokens=cfg.training.max_completion_tokens,
                    )
                    accelerator.backward(sft_loss)
                    loss_value = sft_loss.detach().float().cpu().item()
                    policy_loss_val = 0.0
                    kl_term_val = 0.0
                else:
                    loss_value, policy_loss_val, kl_term_val = perform_training_step(
                        model=model,
                        ref_model=ref_model,
                        samples=selection_result.samples,
                        reward_breakdowns=selection_result.reward_breakdowns,
                        kl_coefficient=cfg.kl_coefficient,
                        device=device,
                        accelerator=accelerator,
                        kl_chunk_size=cfg.training.generation.kl_chunk_size,
                        loss_type=cfg.training.generation.loss_type,
                        clip_epsilon=cfg.training.generation.clip_epsilon,
                        advantage_top_k=cfg.training.advantage_top_k,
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
                        LOGGER.info("Updated ref_model from policy at step %d", global_step)

                if steps_bar is not None:
                    steps_bar.update(1)
                rewards = [breakdown.total for breakdown in selection_result.reward_breakdowns]
                reward_min = min(rewards)
                reward_max = max(rewards)
                reward_std = torch.tensor(rewards, device=device).std(unbiased=False).item()
                if accelerator.is_main_process and global_step % cfg.log_every == 0:
                    avg_reward = sum(rewards) / len(rewards)
                    LOGGER.info(
                        "Step %d | Loss %.4f | PolicyLoss %.4f | KLTerm %.6f | Reward mean %.4f std %.4f min %.4f max %.4f",
                        global_step,
                        loss_value,
                        policy_loss_val,
                        kl_term_val,
                        avg_reward,
                        reward_std,
                        reward_min,
                        reward_max,
                    )

                if global_step % cfg.save_every == 0:
                    accelerator.wait_for_everyone()
                    if accelerator.is_main_process:
                        checkpoint_dir = cfg.training.output_dir / f"step_{global_step}"
                        checkpoint_dir.mkdir(parents=True, exist_ok=True)
                        accelerator.unwrap_model(model).save_pretrained(checkpoint_dir)
                        tokenizer.save_pretrained(checkpoint_dir)

                if cfg.max_train_steps is not None and global_step >= cfg.max_train_steps:
                    accelerator.wait_for_everyone()
                    if accelerator.is_main_process:
                        LOGGER.info("Reached max_train_steps=%d. Stopping training.", cfg.max_train_steps)
                        final_dir = cfg.training.output_dir / "final"
                        final_dir.mkdir(parents=True, exist_ok=True)
                        accelerator.unwrap_model(model).save_pretrained(final_dir)
                        tokenizer.save_pretrained(final_dir)
                    accelerator.end_training()
                    return

            del samples, raw_rollout_samples, raw_reward_breakdowns, selection_result
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if accelerator.is_main_process and progress_bar is not None:
            progress_bar.close()

        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            epoch_dir = cfg.training.output_dir / f"epoch_{epoch + 1}"
            epoch_dir.mkdir(parents=True, exist_ok=True)
            accelerator.unwrap_model(model).save_pretrained(epoch_dir)
            tokenizer.save_pretrained(epoch_dir)
            LOGGER.info("Saved epoch %d checkpoint to %s", epoch + 1, epoch_dir)

    if steps_bar is not None:
        steps_bar.close()

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        final_dir = cfg.training.output_dir / "final"
        final_dir.mkdir(parents=True, exist_ok=True)
        accelerator.unwrap_model(model).save_pretrained(final_dir)
        tokenizer.save_pretrained(final_dir)
        LOGGER.info("Training complete. Final model saved to %s", final_dir)
    accelerator.end_training()



def main() -> None:
    run_training()
