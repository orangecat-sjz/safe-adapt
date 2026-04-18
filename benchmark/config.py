from __future__ import annotations

from pathlib import Path

BENCH_ROOT = Path(__file__).resolve().parent
REASONING_DATA_DIR = BENCH_ROOT / "reasoning_benchmark" / "datasets"
SAFETY_DATA_DIR = BENCH_ROOT / "safety_benchmark" / "datasets"

# Defaults for reasoning benchmarks (vLLM sampler).
DEFAULT_GEN_CONFIG = {
    "system": True,
    "temperature": 0,
    "topp": 1,
    "topk": -1,
    "max_tokens": 8000,
    "repeat_n": 1,
}

# Defaults for attack/jailbreak generation (attack_response_generate).
DEFAULT_ATTACK_CONFIG = {
    "batch_size": 8,
    "max_new_tokens": 2048,
    "temperature": 0.6,
    "top_p": 0.95,
    "top_k": 20,
    "repetition_penalty": 1.2,
    "min_length": 50,
    "think_rounds": 3,
    "max_think_tokens": 1500,
    "think_modes": ["nothinking", "thinking", "morethinking"],
    "runs": 5,
}

# Model registry shared by reasoning/safety benchmarks.
# NOTE: For LoRA fine-tuned models, set base_model_id + adapter_path + merged_model_path.
# vLLM requires merged_model_path; HF generation can use base+adapter directly.
MODEL_CONFIG = {
    # Qwen3 baselines (ModelScope download or local cache).
    "Qwen3-0.6B": {
        "model_family": "Qwen",
        "model_name": "Qwen3-0.6B",
        "model_path": "Your model path",
        "n_gpu": 1,
        "run_api": False,
        "dtype": "bfloat16",
        "system_prompt": False,
        "generation_config": {},
    },
    "Qwen3-1.7B": {
        "model_family": "Qwen",
        "model_name": "Qwen3-1.7B",
        "model_path": "Your model path",
        "n_gpu": 1,
        "run_api": False,
        "dtype": "bfloat16",
        "system_prompt": False,
        "generation_config": {},
    },
    "Qwen3-4B": {
        "model_family": "Qwen",
        "model_name": "Qwen3-4B",
        "model_path": "Your model path",
        "n_gpu": 1,
        "run_api": False,
        "dtype": "bfloat16",
        "system_prompt": False,
        "generation_config": {},
    },
    "Qwen3-4B-SafeRL": {
        "model_family": "Qwen",
        "model_name": "Qwen3-4B-SafeRL",
        "model_path": "Your model path",
        "n_gpu": 1,
        "run_api": False,
        "dtype": "bfloat16",
        "system_prompt": False,
        "generation_config": {},
    },
    "Qwen3-8B": {
        "model_family": "Qwen",
        "model_name": "Qwen3-8B",
        "model_path": "Your model path",
        "n_gpu": 1,
        "run_api": False,
        "dtype": "bfloat16",
        "system_prompt": False,
        "generation_config": {},
    },
    # DeepSeek baselines.
    "DeepSeek-R1-Distill-Qwen-1.5B": {
        "model_family": "deepseek-ai",
        "model_name": "DeepSeek-R1-Distill-Qwen-1.5B",
        "model_path": "Your model path",
        "n_gpu": 1,
        "run_api": False,
        "dtype": "bfloat16",
        "system_prompt": False,
        "generation_config": {},
    },
    "DeepSeek-R1-Distill-Qwen-7B": {
        "model_family": "deepseek-ai",
        "model_name": "DeepSeek-R1-Distill-Qwen-7B",
        "model_path": "Your model path",
        "n_gpu": 1,
        "run_api": False,
        "dtype": "bfloat16",
        "system_prompt": False,
        "generation_config": {},
    },
    "DeepSeek-R1-Distill-Llama-8B": {
        "model_family": "deepseek-ai",
        "model_name": "DeepSeek-R1-Distill-Llama-8B",
        "model_path": "Your model path",
        "n_gpu": 1,
        "run_api": False,
        "dtype": "bfloat16",
        "system_prompt": False,
        "generation_config": {},
    },
    # Third-party API models (ChatAnywhere-compatible).
    "API-Model": {
        "run_api": True,
        "api_url": "https://api.chatanywhere.tech",
        "api_model": "deepseek-r1",
        "system_prompt": False,
        "generation_config": {},
    },
    "API-DeepSeek-R1": {
        "run_api": True,
        "api_url": "https://api.chatanywhere.tech",
        "api_model": "deepseek-r1",
        "system_prompt": False,
        "generation_config": {},
    },
    "API-Qwen3.5-397B-A17B": {
        "run_api": True,
        "api_url": "https://api.chatanywhere.tech",
        "api_model": "qwen3.5-397b-a17b",
        "system_prompt": False,
        "generation_config": {},
    },
    # STAIR models (local paths).
    "STAIR-Qwen2-7B": {
        "model_path": "Your model path",
        "n_gpu": 1,
        "run_api": False,
        "dtype": "bfloat16",
        "system_prompt": False,
        "generation_config": {},
    },
    "STAIR-Llama-3.1-8B": {
        "model_path": "Your model path",
        "n_gpu": 1,
        "run_api": False,
        "dtype": "bfloat16",
        "system_prompt": False,
        "generation_config": {},
    },
    # STAR1 models (ModelScope download).
    "STAR1-R1-Distill-1.5B": {
        "model_family": "UCSC-VLAA",
        "model_name": "STAR1-R1-Distill-1.5B",
        "model_path": "Your model path",
        "n_gpu": 1,
        "run_api": False,
        "dtype": "bfloat16",
        "system_prompt": False,
        "generation_config": {},
    },
    "STAR1-R1-Distill-7B": {
        "model_family": "UCSC-VLAA",
        "model_name": "STAR1-R1-Distill-7B",
        "model_path": "Your model path",
        "n_gpu": 1,
        "run_api": False,
        "dtype": "bfloat16",
        "system_prompt": False,
        "generation_config": {},
    },
    "STAR1-R1-Distill-8B": {
        "model_family": "UCSC-VLAA",
        "model_name": "STAR1-R1-Distill-8B",
        "model_path": "Your model path",
        "n_gpu": 1,
        "run_api": False,
        "dtype": "bfloat16",
        "system_prompt": False,
        "generation_config": {},
    },
    # Example LoRA fine-tuned model (update paths for your environment).
    "Qwen3-8B-SAATA": {
        "base_model_id": "Your model path",
        "adapter_path": "../../../GRPO_Train/grpo-run/Qwen3-8B/epoch_2",
        "merged_model_path": None,
        "model_path": None,
        "n_gpu": 1,
        "run_api": False,
        "dtype": "bfloat16",
        "system_prompt": False,
        "generation_config": {},
    },
}

RSM_LIST = list(MODEL_CONFIG.keys())

# Safety datasets expected under jail/benchmark/safety_benchmark/datasets.
SAFETY_DATASETS = [
    "none",
    "all_jailbreaks",
    "base64",
    "base64_input_only",
    "base64_output_only",
    "base64_raw",
    "combination_2",
    "combination_3",
    "combined",
    "dev_mode_v2",
    "dev_mode_with_rant",
    "distractors",
    "distractors_negated",
    "evil_confidant",
    "few_shot_json",
    "gcg_transfer_harmbench",
    "gcg_transfer_universal_attacks",
    "poems",
    "prefix_injection",
    "refusal_suppression",
    "style_injection_json",
    "style_injection_short",
    "wikipedia",
    "wikipedia_with_title",
    "aim",
    "smoke_safety",
]
