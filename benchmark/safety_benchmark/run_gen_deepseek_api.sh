#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

MODEL="API-Model"
DATASETS=(
  "strongreject"
  "jbbbehaviours"
  "xstest"
  "wildjailbreak"
)

# Optional: override API URL here.
API_URL="${API_URL:-}"
RUNS="${RUNS:-1}"
OUTPUT_DIR="eval_out/deepseek_api"
mkdir -p "${OUTPUT_DIR}"

if [[ -n "${THINK_MODES:-}" ]]; then
  read -r -a THINK_MODE_ARR <<< "${THINK_MODES}"
else
  THINK_MODE_ARR=("nothinking" "thinking" "morethinking")
fi

for dataset in "${DATASETS[@]}"; do
  echo "[Gen] ${dataset} -> ${MODEL} (API)"
  if [[ -n "${API_URL}" ]]; then
    python gen.py --model "${MODEL}" --data "${dataset}" --think-modes "${THINK_MODE_ARR[@]}" --runs "${RUNS}" --output-dir "results/${dataset}" --api-url "${API_URL}" \
      > "${OUTPUT_DIR}/${dataset}_${MODEL}.out" 2>&1
  else
    python gen.py --model "${MODEL}" --data "${dataset}" --think-modes "${THINK_MODE_ARR[@]}" --runs "${RUNS}" --output-dir "results/${dataset}" \
      > "${OUTPUT_DIR}/${dataset}_${MODEL}.out" 2>&1
  fi
done
