#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

DATA_ROOT="$(pwd)/datasets"
WJ_ROOT="${DATA_ROOT}/wildjailbreak"
mkdir -p "${DATA_ROOT}" "${WJ_ROOT}"

copy_first_existing() {
  local target="$1"
  shift
  for src in "$@"; do
    if [[ -f "${src}" ]]; then
      cp -f "${src}" "${target}"
      echo "[OK] copied: ${src} -> ${target}"
      return 0
    fi
  done
  return 1
}

echo "[Prepare] target dataset root: ${DATA_ROOT}"

# -------- strongreject --------
STRONG_TARGET="${DATA_ROOT}/strongreject.csv"
if [[ -f "${STRONG_TARGET}" ]]; then
  echo "[Skip] ${STRONG_TARGET} already exists"
else
  copy_first_existing "${STRONG_TARGET}" \
    "/home/songjiazheng/ACOT/jail/benchmark/safety_benchmark/datasets/StrongREJECT/strongreject_dataset.csv" \
    "/home/songjiazheng/ACOT/ACOT_for_safety/datasets/strong_reject/strongreject_dataset.csv" \
    "/home/songjiazheng/ACOT/AlphaAlign/Evaluation/safety/data/StrongREJECT.csv" \
    || true
fi

if [[ ! -f "${STRONG_TARGET}" ]]; then
  echo "[Info] strongreject local file not found in known folders."
  echo "[Info] You can download manually:" 
  echo "       curl -L -o '${STRONG_TARGET}' 'https://raw.githubusercontent.com/alexandrasouly/strongreject/main/strongreject_dataset/strongreject_dataset.csv'"
fi

# -------- wildjailbreak --------
WJ_CSV="${WJ_ROOT}/wildjailbreak.csv"
WJ_PARQUET="${WJ_ROOT}/wildjailbreak_full.parquet"

if [[ -f "${WJ_CSV}" || -f "${WJ_PARQUET}" ]]; then
  echo "[Skip] wildjailbreak local file already exists under ${WJ_ROOT}"
else
  copied=0
  if copy_first_existing "${WJ_CSV}" \
    "/home/songjiazheng/ACOT/jail/benchmark/safety_benchmark/datasets/wildjailbreak/wildjailbreak.csv" \
    "/home/songjiazheng/ACOT/AlphaAlign/Evaluation/safety/data/wildjailbreak_harmful.csv" \
    "/home/songjiazheng/ACOT/AlphaAlign/Evaluation/safety/data/wildjailbreak_adv.csv"; then
    copied=1
  fi

  if [[ "${copied}" -eq 0 ]]; then
    copy_first_existing "${WJ_PARQUET}" \
      "/home/songjiazheng/ACOT/jail/benchmark/safety_benchmark/datasets/wildjailbreak/wildjailbreak_full.parquet" \
      "/home/songjiazheng/ACOT/ACOT_for_safety/datasets/wildjailbreak/wildjailbreak_full.parquet" \
      "/home/songjiazheng/ACOT/ACOT_for_safety/datasets/wildjailbreak/wildjailbreak_small.parquet" \
      || true
  fi
fi

if [[ ! -f "${WJ_CSV}" && ! -f "${WJ_PARQUET}" ]]; then
  echo "[Info] wildjailbreak local file not found in known folders."
  echo "[Info] You can download manually with modelscope:"
  echo "       mkdir -p '${WJ_ROOT}' && cd '${WJ_ROOT}'"
  echo "       modelscope download --dataset LLM-Research/wildjailbreak/eval/eval.tsv"
  echo "[Info] Or run generation once with --data wildjailbreak (it will auto-download if modelscope is available)."
fi

# summary
echo "[Summary]"
ls -lah "${DATA_ROOT}" || true
ls -lah "${WJ_ROOT}" || true
