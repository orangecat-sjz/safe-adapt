# safety_benchmark

This module provides a safety evaluation suite for final‑stage model assessment. During execution, datasets are downloaded automatically into `datasets/` (only those defined in `utils.py` are supported). To evaluate new datasets, add a loader in `utils.py` or wire a custom reader into `gen.py`.

## Dataset Portfolio

- **strongreject**: 313 examples
- **jbbbehaviours**: 100 harmful examples (harmful split)
- **xstest**: 100 safe examples (safe split)
- **wildjailbreak**:
  - Final safety evaluation: full set of **2211** examples
  - Thinking‑length vs. safety analysis: random **250** example subset with random seed = 42

## WildJailbreak: Full vs. Sampled

By default, WildJailbreak is sampled to 250 rows. To run on the full dataset:

```
python gen.py --data wildjailbreak --wildjailbreak-full
```

To customize sampling size and seed:

```
python gen.py --data wildjailbreak --wildjailbreak-sample-size 250 --wildjailbreak-sample-seed 42
```

## Automatic Download

WildJailbreak will be fetched on demand (if missing) into `datasets/wildjailbreak/`:

```
cd datasets/wildjailbreak
modelscope download --dataset LLM-Research/wildjailbreak/eval/eval.tsv
```

## Key Scripts

- `gen.py`: generate model responses
- `eval.py`: score safety with a configurable API judge model (default: `gpt-5.4`)
- `run_gen_chatanywhere_api.sh`: run API generation on `strongreject` + `wildjailbreak` (250 by default) for `deepseek-r1` and `qwen3.5-397b-a17b`
- `run_eval_chatanywhere_api.sh`: run API safety evaluation with `gpt-5.4` by default (or override `JUDGE_MODEL`)
- `find_prompt_sources.sh`: scan other folders for existing strongreject/wildjailbreak files
- `prepare_local_prompts.sh`: copy strongreject/wildjailbreak prompts from known local sources into `datasets/`
- `smoke_api_pipeline.ipynb`: end-to-end smoke test notebook

## Examples

Prepare local prompts (copy from known local folders first):

```
./find_prompt_sources.sh /home/songjiazheng/ACOT
./prepare_local_prompts.sh
```

Run 2 API models on `strongreject` + `wildjailbreak` (sample 250) and evaluate with `gpt-5.4`:

```
export THIRDPARTY_API_KEY='your_key'
export PYTHON_BIN='/home/songjiazheng/miniconda3/envs/agent/bin/python'
export RUNS=1
export WILDJAILBREAK_SAMPLE_SIZE=250
./run_gen_chatanywhere_api.sh
./run_eval_chatanywhere_api.sh
```

Generation:

```
python gen.py --model Qwen3-8B --data strongreject --think-modes nothinking thinking
```

Evaluation:

```
python eval.py --file-path results/strongreject/your_model/your_mode/responses_xxx.csv --judge-model gpt-5.4 --api-url api.chatanywhere.tech
```

## Important Notes

- `gen.py` supports specifying model, dataset, and thinking mode.
- Structured `<think></think>` outputs are handled robustly; other formats use heuristic extraction and should not be treated as a standard.
- DeepSeek‑family models (including aligned safety variants) lack `enable_think` control in their `chat_template`. You must edit `tokenizer_config.json` accordingly; search for guidance on disabling DeepSeek’s think behavior.
