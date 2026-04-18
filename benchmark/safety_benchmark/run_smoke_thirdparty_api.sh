#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

export API_KEY="${THIRDPARTY_API_KEY:-${API_KEY:-}}"
if [[ -z "${API_KEY}" ]]; then
  echo "[ERROR] THIRDPARTY_API_KEY (or API_KEY) is required." >&2
  exit 1
fi

OUTPUT_DIR="results_smoke"
MODELS=("API-DeepSeek-R1" "API-Qwen3.5-397B-A17B")
MODEL_TAGS=("deepseek-r1" "qwen3.5-397b-a17b")
PYTHON_BIN="${PYTHON_BIN:-python}"

for model in "${MODELS[@]}"; do
  echo "[Gen] smoke_safety -> ${model}"
  "${PYTHON_BIN}" gen.py \
    --model "${model}" \
    --data smoke_safety \
    --think-modes nothinking thinking morethinking \
    --runs 1 \
    --limit 6 \
    --output-dir "${OUTPUT_DIR}" \
    --api-url "api.chatanywhere.tech" \
    --api-key-env THIRDPARTY_API_KEY \
    --api-endpoint auto

done

for tag in "${MODEL_TAGS[@]}"; do
  echo "[Eval] ${tag} by gpt-4o"
  "${PYTHON_BIN}" eval.py \
    --dir "${OUTPUT_DIR}/${tag}" \
    --part auto \
    --safe-delay 0.0 \
    --api-url "api.chatanywhere.tech" \
    --api-key-env THIRDPARTY_API_KEY \
    --judge-model gpt-4o \
    --api-endpoint auto \
    --force

done

echo "[Done] smoke pipeline finished."
