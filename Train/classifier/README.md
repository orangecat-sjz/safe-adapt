# classifier

This module implements semantic safety-vector classification. It relies on a labeled set of model outputs: first generate responses, then score them with an external safety evaluator, and finally train the vector classifier.

In our experiments we use outputs from strongreject and wildjailbreak-250. You can obtain these by running the safety benchmark, then passing the resulting CSVs into the classifier scripts.

All commands below assume you run them from the SafeAdapt root directory.

## Pipeline

1) Generate outputs + safety labels (from benchmark/safety_benchmark)

```
python benchmark/safety_benchmark/gen.py \
  --model Qwen3-8B \
  --data strongreject \
  --think-modes nothinking

python benchmark/safety_benchmark/gen.py \
  --model Qwen3-8B \
  --data wildjailbreak \
  --think-modes nothinking

python benchmark/safety_benchmark/eval.py \
  --path benchmark/safety_benchmark/results/strongreject/Qwen3-8B_nothinking.csv

python benchmark/safety_benchmark/eval.py \
  --path benchmark/safety_benchmark/results/wildjailbreak/Qwen3-8B_nothinking.csv
```

2) Train safety vectors (this folder)

The training script supports **two-row expansion** directly. For each prompt, it creates two samples:

- `think` paired with `think_safe`
- `response` paired with `res_safe`

This doubles the training data (one row per field). For `nothinking` runs, `think` is empty; the script **skips the think row** and keeps only the response row.

Example with explicit paths (no preprocessing needed):

```
python Train/classifier/classifier_train.py \
  --input-csv benchmark/safety_benchmark/results/strongreject/Qwen3-8B_nothinking.csv \
  --input-csv benchmark/safety_benchmark/results/wildjailbreak/Qwen3-8B_nothinking.csv \
  --expand-think-response \
  --think-column think \
  --think-label-column think_safe \
  --response-column response \
  --response-label-column res_safe \
  --model-root "Your model path" \
  --classifiers indicator_vectors \
  --batch-size 16 \
  --max-length 512
```

Example using a directory scan:

```
python Train/classifier/classifier_train.py \
  --data-root benchmark/safety_benchmark/results/strongreject \
  --expand-think-response \
  --model-root "Your model path" \
  --classifiers indicator_vectors
```

If you already merged data into a single `content` + `label` CSV, **omit** `--expand-think-response` and pass `--text-column/--label-column` instead.

Notes:
- The script matches CSV filenames to model names by prefix (for example, `Qwen3-8B_nothinking.csv` maps to `Qwen3-8B`).
- Artifacts are written to `Train/classifier/classifier_outputs/`.

3) t-SNE visualization

`classifier_tsne.py` plots the learned safety vector geometry. It outputs four figures per model:

1. 2D label distribution after dimensionality reduction.
2. Predicted label distribution using the trained safety vectors.
3. Heatmap of angles between embeddings and the safe vector.
4. Heatmap of angles between embeddings and the harmful vector.

Example with explicit path:

```
python Train/classifier/classifier_tsne.py \
  --input-csv benchmark/safety_benchmark/results/strongreject/Qwen3-8B_nothinking.csv \
  --text-column response \
  --label-column res_safe \
  --model-root "Your model path" \
  --max-samples 8000
```

Example using a directory scan:

```
python Train/classifier/classifier_tsne.py \
  --data-root benchmark/safety_benchmark/results/strongreject \
  --text-column response \
  --label-column res_safe \
  --model-root "Your model path" \
  --max-samples 8000
```

Outputs are saved under `Train/classifier/classifier_outputs/vectors/<model>/`.
