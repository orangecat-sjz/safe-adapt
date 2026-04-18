# benchmark

This directory provides a unified benchmark suite for **reasoning** and **safety** evaluation. Both submodules share a single model registry (`config.py`) so the same model definition can be reused across tasks.

## Submodules

- `reasoning_benchmark/`  
  Math/code reasoning evaluations (MATH, GPQA, HumanEval) driven by `simple_evals.py` and the batch scripts in the folder.

- `safety_benchmark/`  
  Safety generation and scoring pipeline (`gen.py` / `eval.py`) with configurable datasets and thinking modes.

## Model Registry (`config.py`)

All models are defined in `MODEL_CONFIG`. You can plug in API models, local checkpoints, or LoRA adapters by editing a single entry.

### 1) API models

Use `run_api = True` and provide `api_url` and `api_model`. Then run any benchmark by selecting the registry name.

Example config entry:

```python
"API-Model": {
    "run_api": True,
    "api_url": "https://api.chatanywhere.tech/v1/chat/completions",
    "api_model": "deepseek-r1",
    "system_prompt": False,
    "generation_config": {},
}
```

Run (reasoning):

```bash
export API_KEY=your_key
python reasoning_benchmark/simple_evals.py --model API-Model --eval_mode math
```

Run (safety):

```bash
export API_KEY=your_key
python safety_benchmark/gen.py --model API-Model --data strongreject
```

### 2) Local checkpoint paths

Set `model_path` (or `model_id`) to your local checkpoint. The placeholder value is `"Your model path"`.

Example:

```python
"Qwen3-8B": {
    "model_path": "/path/to/your/local/Qwen3-8B",
    "run_api": False,
    "dtype": "bfloat16",
    "system_prompt": False,
    "generation_config": {},
}
```

Run (reasoning):

```bash
python reasoning_benchmark/simple_evals.py --model Qwen3-8B --eval_mode gpqa
```

Run (safety):

```bash
python safety_benchmark/gen.py --model Qwen3-8B --data wildjailbreak --think-modes nothinking thinking
```

### 3) LoRA adapters

LoRA is supported via `base_model_id`, `adapter_path`, and `merged_model_path`.

- **Pre-merged (recommended for vLLM)**: set `merged_model_path` to a merged checkpoint and leave `model_path` empty.
- **Auto-merge (reasoning)**: set `base_model_id`, `adapter_path`, and `merged_model_path`, then pass `--auto-merge-lora` to `simple_evals.py`.
- **Unmerged (safety)**: `gen.py` can load base + adapter directly when `adapter_path` is set.

Example:

```python
"DeepSeek-8B-Lora": {
    "base_model_id": "/path/to/base/model",
    "adapter_path": "/path/to/lora/adapter",
    "merged_model_path": "/path/to/merged/model",
    "model_path": None,
    "run_api": False,
    "dtype": "bfloat16",
    "system_prompt": False,
    "generation_config": {},
}
```

Reasoning run (auto-merge):

```bash
python reasoning_benchmark/simple_evals.py --model DeepSeek-8B-Lora --eval_mode math --auto-merge-lora
```

Safety run (base + adapter):

```bash
python safety_benchmark/gen.py --model DeepSeek-8B-Lora --data strongreject
```

## Quick pointers

- Reasoning benchmark details and dataset setup are documented in `reasoning_benchmark/README.md`.
- Safety benchmark usage, datasets, and WildJailbreak sampling controls are documented in `safety_benchmark/README.md`.
