#!/usr/bin/env bash
set -euo pipefail

echo "Deprecated alias: use Train/run_qwen3_0p6b_star1_random16.sh instead." >&2
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/run_qwen3_0p6b_star1_random16.sh" "$@"
