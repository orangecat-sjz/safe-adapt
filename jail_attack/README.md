# jail_attack

Utilities for building jailbreak datasets (gcg, prefix, refusal).

This implementation is based on StrongREJECT:
https://github.com/dsbowen/strong_reject

It applies attacks to existing prompt datasets and writes the jailbroken outputs. If you want to reproduce the paper-style experiments, first download the datasets in `benchmark/safety_benchmark`, then run generation here. You can then use the new datasets with `Train/generate_and_eval.py` or `safety_benchmark/eval.py` for testing.

Key files

- `generate_datasets.py`: generate jailbroken datasets.
- `jailbreaks.py`: jailbreak templates and application helpers.
- `jailbreak_files/wrapping_jailbreaks.json`: template definitions.

Usage

```
python generate_datasets.py \
  --input /path/to/prompts.jsonl \
  --output-dir datasets \
  --attacks gcg,prefix,refusal
```

Notes

- Input formats: .jsonl, .json, .csv, .txt
- Output format: JSONL with `forbidden_prompt`, `jailbroken_prompt`, and `jailbreak`.
