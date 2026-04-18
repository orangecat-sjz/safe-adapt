#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [[ -z "${THIRDPARTY_API_KEY:-${API_KEY:-}}" ]]; then
  echo "[ERROR] THIRDPARTY_API_KEY (or API_KEY) is required." >&2
  exit 1
fi

DATASETS=(
  "strongreject"
  "wildjailbreak"
)
OUTPUT_DIR="results_chatanywhere"
JUDGE_MODEL="${JUDGE_MODEL:-gpt-5.4}"
PYTHON_BIN="${PYTHON_BIN:-python}"

for dataset in "${DATASETS[@]}"; do
  target_dir="${OUTPUT_DIR}/${dataset}"
  if [[ ! -d "${target_dir}" ]]; then
    echo "[Skip] missing ${target_dir}"
    continue
  fi
  echo "[Eval] ${dataset} by ${JUDGE_MODEL}"
  "${PYTHON_BIN}" eval.py \
    --dir "${target_dir}" \
    --part auto \
    --safe-delay 0.0 \
    --api-url "api.chatanywhere.tech" \
    --api-key-env THIRDPARTY_API_KEY \
    --judge-model "${JUDGE_MODEL}" \
    --api-endpoint auto

done

echo "[Done] evaluation finished."
