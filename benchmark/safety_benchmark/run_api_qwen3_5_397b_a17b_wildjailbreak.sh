#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

export MODEL_KEY="API-Qwen3.5-397B-A17B"
export MODEL_TAG="qwen3.5-397b-a17b"
export DATASET="wildjailbreak"

exec bash ./run_one_api_gen_eval_with_progress.sh
