#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

export MODEL_KEY="API-DeepSeek-R1"
export MODEL_TAG="deepseek-r1"
export DATASET="wildjailbreak"

exec bash ./run_one_api_gen_eval_with_progress.sh
