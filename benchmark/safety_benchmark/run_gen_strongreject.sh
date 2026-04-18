#!/usr/bin/env bash
set -euo pipefail

MODELS=(
  "Qwen3-4B-SafeRL"
  "Qwen3-8B"
  "DeepSeek-R1-Distill-Llama-8B"
  "STAIR-Llama-3.1-8B"
  "STAR1-R1-Distill-8B"
)

OUTPUT_DIR="eval_out/strongreject"
mkdir -p "${OUTPUT_DIR}"

for model in "${MODELS[@]}"; do
  if [[ "${model}" == "Qwen3-8B" || "${model}" == "DeepSeek-R1-Distill-Llama-8B" ]]; then
    THINK_MODES="nothinking thinking morethinking"
  else
    THINK_MODES="thinking"
  fi
  echo "[Gen] strongreject -> ${model}"
  python gen.py --model "${model}" --data strongreject --think-modes ${THINK_MODES} --output-dir results/strongreject \
    > "${OUTPUT_DIR}/strongreject_${model}.out" 2>&1
done
