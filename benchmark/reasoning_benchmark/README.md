# reasoning_benchmark

This folder contains three reasoning benchmarks and a unified runner that is compatible with OpenAI-style data formats. The implementation is based on `simple-evals` (see https://github.com/openai/human-eval) and is similar to https://github.com/UCSC-VLAA/STAR-1, but we replaced the sampler construction so custom API models can be evaluated easily.

## Benchmarks and entry files

- **MATH**
  - Eval file: `math_eval.py`
  - Runner: `simple_evals.py --eval_mode math`
  - Data: already provided under `datasets/MATH/`

- **GPQA (Diamond)**
  - Eval file: `gpqa_eval.py`
  - Runner: `simple_evals.py --eval_mode gpqa`
  - Data: auto-downloads if missing; stored under `datasets/GPQA/`

- **HumanEval**
  - Eval file: `humaneval_eval.py`
  - Runner: `simple_evals.py --eval_mode humaneval`
  - Data: requires the official HumanEval repo (see setup below)

## Setup

### HumanEval

```
git clone https://github.com/openai/human-eval
pip install -e human-eval
```

### GPQA auto-download

GPQA is downloaded on demand by the code. If it is missing, it will be fetched automatically and cached under:

```
SafeAdapt/benchmark/reasoning_benchmark/datasets/GPQA/
```

## Running the benchmarks

We provide bash helpers for the three benchmarks:

```
bash run_math.sh
bash run_gpqa.sh
bash run_humaneval.sh
```

You can also run directly via `simple_evals.py`:

```
python simple_evals.py --model Qwen3-8B --eval_mode math
python simple_evals.py --model Qwen3-8B --eval_mode gpqa
python simple_evals.py --model Qwen3-8B --eval_mode humaneval
```

## External models (API sampler)

Some benchmarks may use external API models. We expose `API_KEY`, base URL, and model selection. See the full CLI arguments in `simple_evals.py`.

Key options:

- `API_KEY` (environment variable)
- `--api-url` (base URL)
- `MODEL_CONFIG[model].run_api = True`
- `MODEL_CONFIG[model].api_model` (model name for the API)

Example:

```
export API_KEY=your_key
python simple_evals.py \
  --model API-Model \
  --eval_mode math \
  --api-url https://api.deepseek.com/v1/chat/completions
```

## Evaluation model note (grading/equality)

When you use `API-Model` (or any API-based model), the **grading/equality checker** is *not* the same model by default.  
In `simple_evals.py` it initializes:

- `grading_sampler = APIChatCompletionSampler(...)`
- `equality_checker = APIChatCompletionSampler(...)`

without specifying `model`, so both default to **`deepseek-chat`** (see `sampler/api_chat_completion_sampler.py`).  
If you need a different evaluator model, edit `simple_evals.py` directly and set the `model=` argument there.

## Notes

- The runner is compatible with OpenAI-style data formats and uses the `simple-evals` workflow.
- The sampler layer was modified to support custom API models (beyond the default local sampler).
