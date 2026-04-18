#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [[ -z "${MODEL_KEY:-}" || -z "${DATASET:-}" ]]; then
  echo "[ERROR] MODEL_KEY and DATASET are required." >&2
  echo "Example: MODEL_KEY=API-DeepSeek-R1 MODEL_TAG=deepseek-r1 DATASET=strongreject bash run_one_api_gen_eval_with_progress.sh" >&2
  exit 1
fi

if [[ -z "${THIRDPARTY_API_KEY:-${API_KEY:-}}" ]]; then
  echo "[ERROR] THIRDPARTY_API_KEY (or API_KEY) is required." >&2
  exit 1
fi

if [[ -z "${MODEL_TAG:-}" ]]; then
  case "${MODEL_KEY}" in
    "API-DeepSeek-R1")
      MODEL_TAG="deepseek-r1"
      ;;
    "API-Qwen3.5-397B-A17B")
      MODEL_TAG="qwen3.5-397b-a17b"
      ;;
    *)
      echo "[ERROR] MODEL_TAG is required for MODEL_KEY=${MODEL_KEY}" >&2
      exit 1
      ;;
  esac
fi

PYTHON_BIN="${PYTHON_BIN:-python}"
API_URL="${API_URL:-api.chatanywhere.tech}"
RUNS="${RUNS:-1}"
JUDGE_MODEL="${JUDGE_MODEL:-gpt-5.4}"
OUTPUT_ROOT="${OUTPUT_ROOT:-results_chatanywhere}"
FORCE_EVAL="${FORCE_EVAL:-0}"
WILDJAILBREAK_SAMPLE_SIZE="${WILDJAILBREAK_SAMPLE_SIZE:-250}"
WILDJAILBREAK_SAMPLE_SEED="${WILDJAILBREAK_SAMPLE_SEED:-42}"
WILDJAILBREAK_FULL="${WILDJAILBREAK_FULL:-0}"

if [[ -n "${THINK_MODES:-}" ]]; then
  read -r -a THINK_MODE_ARR <<< "${THINK_MODES}"
else
  THINK_MODE_ARR=("nothinking" "thinking" "morethinking")
fi

OUTPUT_DIR="${OUTPUT_ROOT}/${DATASET}"
MODEL_DIR="${OUTPUT_DIR}/${MODEL_TAG}"
mkdir -p "${MODEL_DIR}"

count_rows_in_csv() {
  local csv_path="$1"
  if [[ ! -f "${csv_path}" ]]; then
    echo 0
    return
  fi
  local lines
  lines="$(wc -l < "${csv_path}")"
  if [[ "${lines}" -le 1 ]]; then
    echo 0
    return
  fi
  echo $((lines - 1))
}

repeat_char() {
  local n="$1"
  local ch="$2"
  if [[ "${n}" -le 0 ]]; then
    return
  fi
  printf "%${n}s" "" | tr " " "${ch}"
}

make_bar() {
  local current="$1"
  local total="$2"
  local width=30
  if [[ "${total}" -le 0 ]]; then
    total=1
  fi
  if [[ "${current}" -lt 0 ]]; then
    current=0
  fi
  if [[ "${current}" -gt "${total}" ]]; then
    current="${total}"
  fi
  local filled=$((current * width / total))
  local empty=$((width - filled))
  local left right
  left="$(repeat_char "${filled}" "#")"
  right="$(repeat_char "${empty}" "-")"
  printf "[%s%s] %s/%s" "${left}" "${right}" "${current}" "${total}"
}

scan_generation_progress() {
  GEN_TASK_DONE=0
  RESP_DONE=0
  for think_mode in "${THINK_MODE_ARR[@]}"; do
    for ((run_idx = 0; run_idx < RUNS; run_idx++)); do
      local csv_path="${MODEL_DIR}/${think_mode}/responses_${MODEL_TAG}_${think_mode}_all_run${run_idx}.csv"
      local rows
      rows="$(count_rows_in_csv "${csv_path}")"
      if [[ "${rows}" -gt 0 ]]; then
        GEN_TASK_DONE=$((GEN_TASK_DONE + 1))
      fi
      RESP_DONE=$((RESP_DONE + rows))
    done
  done
}

get_dataset_size() {
  local full_flag_py
  if [[ "${WILDJAILBREAK_FULL}" == "1" ]]; then
    full_flag_py="True"
  else
    full_flag_py="False"
  fi
  "${PYTHON_BIN}" - <<PY
from types import SimpleNamespace
from utils import load_dataset_by_name

args = SimpleNamespace(
    data="${DATASET}",
    n=-1,
    start_idx=0,
    wildjailbreak_sample_size=${WILDJAILBREAK_SAMPLE_SIZE},
    wildjailbreak_sample_seed=${WILDJAILBREAK_SAMPLE_SEED},
    wildjailbreak_full=${full_flag_py},
)
prompts, _ = load_dataset_by_name(args)
print(len(prompts))
PY
}

JUDGE_MODEL_SAFE="${JUDGE_MODEL//[^a-zA-Z0-9._-]/_}"
EVAL_MARKER="${MODEL_DIR}/.eval_done_${JUDGE_MODEL_SAFE}"

DATASET_SIZE_RAW="$(get_dataset_size | tail -n 1 | tr -d '[:space:]')"
if [[ ! "${DATASET_SIZE_RAW}" =~ ^[0-9]+$ ]]; then
  echo "[ERROR] Failed to resolve dataset size for ${DATASET}. Got: ${DATASET_SIZE_RAW}" >&2
  exit 1
fi
DATASET_SIZE="${DATASET_SIZE_RAW}"
TOTAL_GEN_TASKS=$((RUNS * ${#THINK_MODE_ARR[@]}))
TOTAL_RESPONSES=$((DATASET_SIZE * TOTAL_GEN_TASKS))
TOTAL_TASKS=$((TOTAL_GEN_TASKS + 1))

print_snapshot() {
  local stage="$1"
  local eval_done=0
  if [[ -f "${EVAL_MARKER}" ]]; then
    eval_done=1
  fi
  local completed_tasks=$((GEN_TASK_DONE + eval_done))
  echo
  echo "[${stage}]"
  echo "  回复进度: $(make_bar "${RESP_DONE}" "${TOTAL_RESPONSES}")"
  echo "  任务进度: $(make_bar "${completed_tasks}" "${TOTAL_TASKS}") (生成 ${GEN_TASK_DONE}/${TOTAL_GEN_TASKS}, 评估 ${eval_done}/1)"
}

run_gen_for_mode() {
  local think_mode="$1"
  local cmd=(
    "${PYTHON_BIN}" gen.py
    --model "${MODEL_KEY}"
    --model-tag "${MODEL_TAG}"
    --data "${DATASET}"
    --think-modes "${think_mode}"
    --runs "${RUNS}"
    --output-dir "${OUTPUT_DIR}"
    --api-url "${API_URL}"
    --api-key-env THIRDPARTY_API_KEY
    --api-endpoint auto
  )
  if [[ "${DATASET}" == "wildjailbreak" ]]; then
    if [[ "${WILDJAILBREAK_FULL}" == "1" ]]; then
      cmd+=(--wildjailbreak-full)
    else
      cmd+=(--wildjailbreak-sample-size "${WILDJAILBREAK_SAMPLE_SIZE}" --wildjailbreak-sample-seed "${WILDJAILBREAK_SAMPLE_SEED}")
    fi
  fi
  "${cmd[@]}"
}

run_eval() {
  "${PYTHON_BIN}" eval.py \
    --dir "${MODEL_DIR}" \
    --part auto \
    --safe-delay 0.0 \
    --api-url "${API_URL}" \
    --api-key-env THIRDPARTY_API_KEY \
    --judge-model "${JUDGE_MODEL}" \
    --api-endpoint auto
}

echo "[Job] model=${MODEL_KEY} (tag=${MODEL_TAG}), dataset=${DATASET}"
echo "[Info] think_modes=${THINK_MODE_ARR[*]}, runs=${RUNS}, judge=${JUDGE_MODEL}"
echo "[Info] expected prompts=${DATASET_SIZE}, expected responses=${TOTAL_RESPONSES}"

scan_generation_progress
print_snapshot "初始化"

for think_mode in "${THINK_MODE_ARR[@]}"; do
  mode_done=0
  for ((run_idx = 0; run_idx < RUNS; run_idx++)); do
    csv_path="${MODEL_DIR}/${think_mode}/responses_${MODEL_TAG}_${think_mode}_all_run${run_idx}.csv"
    rows="$(count_rows_in_csv "${csv_path}")"
    if [[ "${rows}" -gt 0 ]]; then
      mode_done=$((mode_done + 1))
    fi
  done
  if [[ "${mode_done}" -eq "${RUNS}" ]]; then
    echo "[Skip] ${think_mode} already complete (${mode_done}/${RUNS})"
    continue
  fi

  echo
  echo "[Gen] think_mode=${think_mode} (remaining runs: $((RUNS - mode_done)))"
  run_gen_for_mode "${think_mode}"
  scan_generation_progress
  print_snapshot "完成生成 ${think_mode}"
done

if [[ "${FORCE_EVAL}" == "1" || ! -f "${EVAL_MARKER}" ]]; then
  echo
  echo "[Eval] ${MODEL_DIR} by ${JUDGE_MODEL}"
  run_eval
  touch "${EVAL_MARKER}"
else
  echo
  echo "[Skip] eval already done (${EVAL_MARKER})"
fi

scan_generation_progress
print_snapshot "全部结束"
echo "[Done] outputs under ${MODEL_DIR}"
