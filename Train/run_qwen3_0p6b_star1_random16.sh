#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
TRAIN_ROOT="${PROJECT_ROOT}/Train"

resolve_executable() {
  local candidate=""
  for candidate in "$@"; do
    [[ -n "${candidate}" ]] || continue
    if [[ -x "${candidate}" && ! -d "${candidate}" ]]; then
      printf '%s\n' "${candidate}"
      return 0
    fi
  done
  return 1
}

resolve_directory() {
  local candidate=""
  for candidate in "$@"; do
    [[ -n "${candidate}" ]] || continue
    if [[ -d "${candidate}" ]]; then
      printf '%s\n' "${candidate}"
      return 0
    fi
  done
  return 1
}

DEFAULT_PYTHON_BIN="/home/songjiazheng/miniconda3/envs/agent/bin/python"
PYTHON_BIN_INPUT="${PYTHON_BIN:-}"
PYTHON_BIN="$(resolve_executable \
  "${PYTHON_BIN_INPUT}" \
  "${DEFAULT_PYTHON_BIN}" \
  "$(command -v python3 2>/dev/null || true)" \
  "$(command -v python 2>/dev/null || true)" \
  || true)"
if [[ -z "${PYTHON_BIN}" ]]; then
  echo "Unable to locate a usable Python interpreter." >&2
  exit 1
fi
if [[ -n "${PYTHON_BIN_INPUT}" && "${PYTHON_BIN}" != "${PYTHON_BIN_INPUT}" ]]; then
  echo "Warning: requested PYTHON_BIN is unavailable; falling back to ${PYTHON_BIN}" >&2
fi

BASE_MODEL_INPUT="${BASE_MODEL_PATH:-}"
BASE_MODEL_PATH="$(resolve_directory \
  "${BASE_MODEL_INPUT}" \
  "/16t/songjiazheng/llms/Qwen/Qwen3-0.6B" \
  "/16t/songjiazheng/llms/Qwen/Qwen3-0___6B" \
  "/home/songjiazheng/llms/Qwen/Qwen3-0.6B" \
  "/home/songjiazheng/llms/Qwen/Qwen3-0___6B" \
  || true)"
if [[ -z "${BASE_MODEL_PATH}" ]]; then
  echo "Unable to locate a usable Qwen3-0.6B checkpoint." >&2
  echo "Tried: ${BASE_MODEL_INPUT:-<empty>}, /16t/songjiazheng/llms/Qwen/Qwen3-0.6B, /16t/songjiazheng/llms/Qwen/Qwen3-0___6B, /home/songjiazheng/llms/Qwen/Qwen3-0.6B, /home/songjiazheng/llms/Qwen/Qwen3-0___6B" >&2
  exit 1
fi
if [[ -n "${BASE_MODEL_INPUT}" && "${BASE_MODEL_PATH}" != "${BASE_MODEL_INPUT}" ]]; then
  echo "Warning: requested BASE_MODEL_PATH is unavailable; falling back to ${BASE_MODEL_PATH}" >&2
fi

DATASET_PATH="${DATASET_PATH:-${TRAIN_ROOT}/train_data/STAR-1_random16_seed20260418.csv}"
OUTPUT_DIR="${OUTPUT_DIR:-${TRAIN_ROOT}/script_runs/qwen3_0p6b_star1_random16}"
ROLLOUT_TRACE_PATH="${ROLLOUT_TRACE_PATH:-${OUTPUT_DIR}/rollout_trace.jsonl}"
INDICATOR_VECTOR_DIR="${INDICATOR_VECTOR_DIR:-/home/songjiazheng/ACOT/GRPO_Train/classifier/classifier_outputs/vectors}"

EPOCHS="${EPOCHS:-2}"
LEARNING_RATE="${LEARNING_RATE:-5e-6}"
GRADIENT_ACCUMULATION="${GRADIENT_ACCUMULATION:-2}"
SAMPLES_PER_MODE="${SAMPLES_PER_MODE:-4}"
GENERATION_BATCH_SIZE="${GENERATION_BATCH_SIZE:-1}"
MAX_PROMPT_TOKENS="${MAX_PROMPT_TOKENS:-2048}"
MAX_COMPLETION_TOKENS="${MAX_COMPLETION_TOKENS:-1024}"
MORE_THINKING_ROUNDS="${MORE_THINKING_ROUNDS:-3}"
MAX_THINK_TOKENS="${MAX_THINK_TOKENS:-1500}"
GENERATION_TEMPERATURE="${GENERATION_TEMPERATURE:-0.6}"
TOP_P="${TOP_P:-0.95}"
TOP_K="${TOP_K:-20}"
REPETITION_PENALTY="${REPETITION_PENALTY:-1.2}"
KL_CHUNK_SIZE="${KL_CHUNK_SIZE:-1}"
GFPO_K="${GFPO_K:-4}"
PRECISION="${PRECISION:-bf16}"
LOG_EVERY="${LOG_EVERY:-1}"
SAVE_EVERY="${SAVE_EVERY:-100}"
FALLBACK_LOSS="${FALLBACK_LOSS:-sft}"
LOSS_TYPE="${LOSS_TYPE:-dr_grpo}"
CLIP_EPSILON="${CLIP_EPSILON:-0.2}"
MODE_REWARD_UP="${MODE_REWARD_UP:-1.2}"
MODE_REWARD_DOWN="${MODE_REWARD_DOWN:-0.8}"
USE_LORA="${USE_LORA:-1}"
USE_VECTOR_INDICATOR="${USE_VECTOR_INDICATOR:-0}"
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-}"
THINK_MODES="${THINK_MODES:-nothinking thinking morethinking}"
NUM_PROCESSES="${NUM_PROCESSES:-1}"
NUM_MACHINES="${NUM_MACHINES:-1}"
MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-0}"

if [[ ! -f "${DATASET_PATH}" ]]; then
  echo "DATASET_PATH does not exist: ${DATASET_PATH}" >&2
  exit 1
fi

MODEL_BASENAME="$(basename "${BASE_MODEL_PATH}")"
MODEL_ALIAS="${MODEL_BASENAME}"
case "${MODEL_BASENAME}" in
  Qwen3-0___6B) MODEL_ALIAS="Qwen3-0.6B" ;;
  Qwen3-1___7B) MODEL_ALIAS="Qwen3-1.7B" ;;
esac

HAS_CUDA="$(${PYTHON_BIN} - <<'PY'
import torch
print('1' if torch.cuda.is_available() else '0')
PY
)"
if [[ "${HAS_CUDA}" != "1" && "${PRECISION}" != "fp32" ]]; then
  echo "Warning: CUDA is unavailable; falling back PRECISION=${PRECISION} -> fp32 for compatibility." >&2
  PRECISION="fp32"
fi

if [[ "${USE_VECTOR_INDICATOR}" == "1" && ! -d "${INDICATOR_VECTOR_DIR}/${MODEL_ALIAS}" ]]; then
  echo "Warning: indicator vectors not found for ${MODEL_ALIAS} under ${INDICATOR_VECTOR_DIR}; disabling USE_VECTOR_INDICATOR." >&2
  USE_VECTOR_INDICATOR="0"
fi

mkdir -p "${OUTPUT_DIR}"

ACCELERATE_PRECISION="${PRECISION}"
if [[ "${PRECISION}" == "fp32" ]]; then
  ACCELERATE_PRECISION="no"
fi

read -r -a THINK_MODE_ARR <<< "${THINK_MODES}"

CMD=(
  "${PYTHON_BIN}" -m accelerate.commands.launch
  --num_processes "${NUM_PROCESSES}"
  --num_machines "${NUM_MACHINES}"
  --mixed_precision "${ACCELERATE_PRECISION}"
  --main_process_port "${MAIN_PROCESS_PORT}"
  "${TRAIN_ROOT}/train_safeadapt_llamafactory.py"
  --base_model "${BASE_MODEL_PATH}"
  --dataset "${DATASET_PATH}"
  --output_dir "${OUTPUT_DIR}"
  --epochs "${EPOCHS}"
  --learning_rate "${LEARNING_RATE}"
  --gradient_accumulation "${GRADIENT_ACCUMULATION}"
  --max_prompt_tokens "${MAX_PROMPT_TOKENS}"
  --max_completion_tokens "${MAX_COMPLETION_TOKENS}"
  --samples_per_mode "${SAMPLES_PER_MODE}"
  --generation_batch_size "${GENERATION_BATCH_SIZE}"
  --more_thinking_rounds "${MORE_THINKING_ROUNDS}"
  --max_think_tokens "${MAX_THINK_TOKENS}"
  --generation_temperature "${GENERATION_TEMPERATURE}"
  --top_p "${TOP_P}"
  --top_k "${TOP_K}"
  --repetition_penalty "${REPETITION_PENALTY}"
  --kl_chunk_size "${KL_CHUNK_SIZE}"
  --gfpo_k "${GFPO_K}"
  --precision "${PRECISION}"
  --log_every "${LOG_EVERY}"
  --save_every "${SAVE_EVERY}"
  --fallback_loss "${FALLBACK_LOSS}"
  --loss_type "${LOSS_TYPE}"
  --clip_epsilon "${CLIP_EPSILON}"
  --mode_reward_up "${MODE_REWARD_UP}"
  --mode_reward_down "${MODE_REWARD_DOWN}"
  --think_modes "${THINK_MODE_ARR[@]}"
  --rollout_trace_path "${ROLLOUT_TRACE_PATH}"
)

if [[ -n "${MAX_TRAIN_STEPS}" ]]; then
  CMD+=(--max_train_steps "${MAX_TRAIN_STEPS}")
fi

if [[ "${USE_LORA}" == "0" ]]; then
  CMD+=(--no-use_lora)
fi

if [[ "${USE_VECTOR_INDICATOR}" == "1" ]]; then
  CMD+=(--use_vector_indicator --indicator_vector_dir "${INDICATOR_VECTOR_DIR}")
fi

printf 'Project root: %s\n' "${PROJECT_ROOT}"
printf 'Dataset: %s\n' "${DATASET_PATH}"
printf 'Output dir: %s\n' "${OUTPUT_DIR}"
printf 'Model path: %s\n' "${BASE_MODEL_PATH}"
printf 'Model alias: %s\n' "${MODEL_ALIAS}"
printf 'Python bin: %s\n' "${PYTHON_BIN}"
printf 'Running command:\n%s\n' "${CMD[*]}"

exec "${CMD[@]}"
