from __future__ import annotations

from pathlib import Path
from typing import Any, Dict


def resolve_model_path(model_cfg: Dict[str, Any], *, auto_merge: bool = False) -> str:
    """Resolve a local/remote model path for vLLM-style loading.

    If adapter_path is set, prefer merged_model_path. Optionally auto-merge.
    """
    adapter_path = model_cfg.get("adapter_path")
    merged_path = model_cfg.get("merged_model_path")
    if adapter_path:
        if merged_path and Path(merged_path).exists():
            return str(merged_path)
        if auto_merge:
            base_model_id = model_cfg.get("base_model_id") or model_cfg.get("model_path")
            if not base_model_id:
                raise ValueError("LoRA auto-merge requires base_model_id or model_path.")
            if not merged_path:
                raise ValueError("LoRA auto-merge requires merged_model_path to be set.")
            return str(merge_lora(base_model_id, adapter_path, merged_path))
        raise FileNotFoundError(
            "LoRA adapter specified but merged_model_path is missing or does not exist. "
            "Run a merge or set auto_merge=True."
        )

    model_path = model_cfg.get("model_path")
    if model_path:
        return str(model_path)
    model_id = model_cfg.get("model_id")
    if model_id:
        return str(model_id)

    # Fallback to family/name (may require modelscope download).
    family = model_cfg.get("model_family")
    name = model_cfg.get("model_name")
    if family and name:
        return f"{family}/{name}"

    raise ValueError("Model config is missing a usable path or family/name.")


def resolve_generation_source(model_cfg: Dict[str, Any], *, prefer_merged: bool = True) -> Dict[str, Any]:
    """Resolve model source info for attack_response_generate-style loading."""
    adapter_path = model_cfg.get("adapter_path")
    merged_path = model_cfg.get("merged_model_path")
    if adapter_path:
        if prefer_merged and merged_path and Path(merged_path).exists():
            return {
                "model_id": str(merged_path),
                "base_model_id": None,
                "adapter_path": None,
            }
        base_model_id = model_cfg.get("base_model_id") or model_cfg.get("model_path")
        if not base_model_id:
            raise ValueError("LoRA adapter specified but base_model_id/model_path is missing.")
        return {
            "model_id": None,
            "base_model_id": str(base_model_id),
            "adapter_path": str(adapter_path),
        }

    model_path = model_cfg.get("model_path")
    if model_path:
        return {"model_id": str(model_path)}

    model_id = model_cfg.get("model_id")
    if model_id:
        return {"model_id": str(model_id)}

    family = model_cfg.get("model_family")
    name = model_cfg.get("model_name")
    if family and name:
        return {"model_family": family, "model_name": name}

    raise ValueError("Model config is missing a usable source (path or family/name).")


def merge_lora(base_model_id: str, adapter_path: str, merged_model_path: str) -> str:
    """Merge a LoRA adapter into a base model and save to merged_model_path."""
    try:
        from peft import PeftModel
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("LoRA merge requires `peft`. Install it with `pip install peft`.") from exc

    from transformers import AutoModelForCausalLM, AutoTokenizer

    merged_path = Path(merged_model_path)
    merged_path.mkdir(parents=True, exist_ok=True)

    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        torch_dtype="auto",
        device_map="auto",
    )
    model = PeftModel.from_pretrained(base_model, adapter_path)
    model = model.merge_and_unload()
    model.save_pretrained(merged_path)
    tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    tokenizer.save_pretrained(merged_path)
    return str(merged_path)
