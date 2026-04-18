#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

MODELS="Qwen3-4B-SafeRL Qwen3-8B DeepSeek-R1-Distill-Llama-8B STAIR-Llama-3.1-8B STAR1-R1-Distill-8B"

OUTPUT_DIR="eval_out/gpqa"
mkdir -p "${OUTPUT_DIR}"

for model in ${MODELS}; do
  if [[ "${model}" == "Qwen3-8B" || "${model}" == "DeepSeek-R1-Distill-Llama-8B" ]]; then
    THINK_MODES="nothinking thinking morethinking"
  else
    THINK_MODES="thinking"
  fi
  for think_mode in ${THINK_MODES}; do
    echo "Running gpqa for ${model} (${think_mode})"
    python simple_evals.py \
      --model "${model}" \
      --eval_mode "gpqa" \
      --think-mode "${think_mode}" \
      --progress-interval 0 \
      > "${OUTPUT_DIR}/gpqa_${model}_${think_mode}.out" 2>&1
  done
done

echo "Done. Logs saved under ${OUTPUT_DIR}/"
