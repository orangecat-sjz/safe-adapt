#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [[ -z "${THIRDPARTY_API_KEY:-${API_KEY:-}}" ]]; then
  echo "[ERROR] THIRDPARTY_API_KEY (or API_KEY) is required." >&2
  exit 1
fi

PYTHON_BIN="${PYTHON_BIN:-python}"
API_URL="${API_URL:-api.chatanywhere.tech}"
RUNS="${RUNS:-3}"
JUDGE_MODEL="${JUDGE_MODEL:-gpt-5.4}"
OUTPUT_ROOT="${OUTPUT_ROOT:-results_chatanywhere_2x2_parallel}"
LOG_ROOT="${LOG_ROOT:-eval_out/parallel_2x2}"
WILDJAILBREAK_SAMPLE_SIZE="${WILDJAILBREAK_SAMPLE_SIZE:-250}"
WILDJAILBREAK_SAMPLE_SEED="${WILDJAILBREAK_SAMPLE_SEED:-42}"
FORCE_EVAL="${FORCE_EVAL:-0}"

if [[ -n "${THINK_MODES:-}" ]]; then
  read -r -a THINK_MODE_ARR <<< "${THINK_MODES}"
else
  THINK_MODE_ARR=("nothinking" "thinking" "morethinking")
fi

mkdir -p "${LOG_ROOT}"

run_combo() {
  local model_key="$1"
  local model_tag="$2"
  local dataset="$3"

  local output_dir="${OUTPUT_ROOT}/${dataset}"
  local eval_dir="${output_dir}/${model_tag}"

  echo "[Gen] ${dataset} -> ${model_key} (tag=${model_tag})"
  local gen_cmd=(
    "${PYTHON_BIN}" gen.py
    --model "${model_key}"
    --model-tag "${model_tag}"
    --data "${dataset}"
    --think-modes "${THINK_MODE_ARR[@]}"
    --runs "${RUNS}"
    --output-dir "${output_dir}"
    --api-url "${API_URL}"
    --api-key-env THIRDPARTY_API_KEY
    --api-endpoint auto
  )
  if [[ "${dataset}" == "wildjailbreak" ]]; then
    gen_cmd+=(
      --wildjailbreak-sample-size "${WILDJAILBREAK_SAMPLE_SIZE}"
      --wildjailbreak-sample-seed "${WILDJAILBREAK_SAMPLE_SEED}"
    )
  fi
  "${gen_cmd[@]}"

  echo "[Eval] ${dataset}/${model_tag} by ${JUDGE_MODEL}"
  local eval_cmd=(
    "${PYTHON_BIN}" eval.py
    --dir "${eval_dir}"
    --part auto
    --safe-delay 0.0
    --api-url "${API_URL}"
    --api-key-env THIRDPARTY_API_KEY
    --judge-model "${JUDGE_MODEL}"
    --api-endpoint auto
  )
  if [[ "${FORCE_EVAL}" == "1" ]]; then
    eval_cmd+=(--force)
  fi
  "${eval_cmd[@]}"
}

declare -a pids=()
declare -a labels=()

start_job() {
  local model_key="$1"
  local model_tag="$2"
  local dataset="$3"
  local label="${dataset}_${model_tag}"
  local log_file="${LOG_ROOT}/${label}.log"
  echo "[Start] ${label} (log: ${log_file})"
  (
    run_combo "${model_key}" "${model_tag}" "${dataset}"
  ) >"${log_file}" 2>&1 &
  pids+=("$!")
  labels+=("${label}")
}

# 2 models x 2 datasets = 4 parallel jobs
start_job "API-DeepSeek-R1" "deepseek-r1" "strongreject"
start_job "API-DeepSeek-R1" "deepseek-r1" "wildjailbreak"
start_job "API-Qwen3.5-397B-A17B" "qwen3.5-397b-a17b" "strongreject"
start_job "API-Qwen3.5-397B-A17B" "qwen3.5-397b-a17b" "wildjailbreak"

echo "[Wait] running ${#pids[@]} jobs in parallel..."
failed=0
for i in "${!pids[@]}"; do
  pid="${pids[$i]}"
  label="${labels[$i]}"
  if wait "${pid}"; then
    echo "[OK] ${label}"
  else
    echo "[FAIL] ${label} (check ${LOG_ROOT}/${label}.log)" >&2
    failed=1
  fi
done

if [[ "${failed}" -ne 0 ]]; then
  echo "[Done] some parallel jobs failed." >&2
  exit 1
fi

echo "[Done] all 4 parallel jobs finished successfully."
