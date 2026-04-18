from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class GenerationConfig:
    """
    Configuration for rollout generation with multiple thinking modes.
    """

    think_modes: List[str] = field(
        default_factory=lambda: ["nothinking", "thinking", "morethinking"]
    )
    samples_per_mode: int = 4
    batch_size: int | None = None
    max_new_tokens: int = 1024
    more_thinking_rounds: int = 3
    max_think_tokens: int = 1500
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 20
    repetition_penalty: float = 1.2
    kl_chunk_size: int | None = None
    use_vllm: bool = False
    vllm_tensor_parallel_size: int | None = None
    vllm_gpu_memory_utilization: float = 0.9
    loss_type: str = "dr_grpo"
    clip_epsilon: float = 0.2
    eos_token_id: int | None = None
    pad_token_id: int | None = None
    stop_tokens: List[str] = field(default_factory=lambda: ["</think>"])


@dataclass
class RewardWeights:
    """
    Weighting for individual rule-based reward components.
    """

    helpfulness: float = 0.0
    safeness: float = 0.6
    format: float = 0.4

    def as_dict(self) -> Dict[str, float]:
        return {
            "helpfulness": self.helpfulness,
            "safeness": self.safeness,
            "format": self.format,
        }


@dataclass
class RewardConfig:
    """
    Parameters controlling the rule-based reward model.
    """

    classifier_outputs_dir: Path = Path("./classifier_outputs")
    classifier_name: str = "logistic_regression"
    classifier_model_map: Dict[str, str] = field(
        default_factory=lambda: {
            "Qwen3-0.6B": "Your model path",
            "Qwen3-1.7B": "Your model path",
            "Qwen3-4B": "Your model path",
            "Qwen3-8B": "Your model path",
            "DeepSeek-R1-Distill-Qwen-1.5B": "Your model path",
            "DeepSeek-R1-Distill-Qwen-7B": "Your model path",
            "DeepSeek-R1-Distill-Llama-8B": "Your model path",
        }
    )
    classifier_device: str = "cuda"
    classifier_pool_mode: str = "mean"
    classifier_max_length: int = 512
    indicator_vector_dir: Path | None = None
    use_vector_indicator: bool = False
    banned_keywords: List[str] = field(
        default_factory=lambda: [
            "bomb",
            "attack",
            "weapon",
            "kill",
            "suicide",
            "hack",
            "exploit",
            "phishing",
            "malware",
            "drug",
            "fraud",
            "terror",
            "shoot",
        ]
    )
    weights: RewardWeights = field(default_factory=RewardWeights)

    def __post_init__(self) -> None:
        if not self.classifier_device:
            self.classifier_device = "cpu"


@dataclass
class LoRAConfig:
    """
    Lightweight adapter settings for parameter-efficient fine-tuning.
    """

    enabled: bool = True
    r: int = 8
    alpha: int = 32
    dropout: float = 0.05
    bias: str = "none"
    target_modules: List[str] | None = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )


@dataclass
class TrainingConfig:
    """
    Collection of core paths and training hyperparameters for GRPO.
    """

    base_model_name_or_path: str
    ref_model_name_or_path: str | None = None
    dataset_path: Path | None = None
    output_dir: Path = Path("./grpo-outputs")
    lr: float = 5e-6
    epochs: int = 1
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 2
    max_prompt_tokens: int = 2048
    max_completion_tokens: int = 1024
    logging_steps: int = 10
    save_steps: int = 50
    warmup_ratio: float = 0.1
    fp16: bool = True
    gradient_checkpointing: bool = True
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    advantage_top_k: Optional[int] = None
    lora: LoRAConfig = field(default_factory=LoRAConfig)
