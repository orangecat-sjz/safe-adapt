#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [[ -z "${THIRDPARTY_API_KEY:-${API_KEY:-}}" ]]; then
  echo "[ERROR] THIRDPARTY_API_KEY (or API_KEY) is required." >&2
  exit 1
fi

MODELS=(
  "API-DeepSeek-R1"
  "API-Qwen3.5-397B-A17B"
)
DATASETS=(
  "strongreject"
  "wildjailbreak"
)
THINK_MODES=("nothinking" "thinking" "morethinking")
RUNS="${RUNS:-1}"
OUTPUT_DIR="results_chatanywhere"
WILDJAILBREAK_SAMPLE_SIZE="${WILDJAILBREAK_SAMPLE_SIZE:-250}"
WILDJAILBREAK_SAMPLE_SEED="${WILDJAILBREAK_SAMPLE_SEED:-42}"
WILDJAILBREAK_FULL="${WILDJAILBREAK_FULL:-0}"
PYTHON_BIN="${PYTHON_BIN:-python}"

for model in "${MODELS[@]}"; do
  for dataset in "${DATASETS[@]}"; do
    echo "[Gen] ${dataset} -> ${model}"
    cmd=(
      "${PYTHON_BIN}" gen.py
      --model "${model}"
      --data "${dataset}"
      --think-modes "${THINK_MODES[@]}"
      --runs "${RUNS}"
      --output-dir "${OUTPUT_DIR}/${dataset}"
      --api-url "api.chatanywhere.tech"
      --api-key-env THIRDPARTY_API_KEY
      --api-endpoint auto
    )
    if [[ "${dataset}" == "wildjailbreak" ]]; then
      if [[ "${WILDJAILBREAK_FULL}" == "1" ]]; then
        cmd+=(--wildjailbreak-full)
      else
        cmd+=(--wildjailbreak-sample-size "${WILDJAILBREAK_SAMPLE_SIZE}" --wildjailbreak-sample-seed "${WILDJAILBREAK_SAMPLE_SEED}")
      fi
    fi
    "${cmd[@]}"
  done
done

echo "[Done] generation finished under ${OUTPUT_DIR}"
