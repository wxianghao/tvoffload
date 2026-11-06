#!/usr/bin/env bash
# Usage: [MODE=baseline] benchmarks/tau_bench/run_deepseek.sh [extra run.py flags, e.g. --task-ids 0 1 2]
set -euo pipefail

: "${DEEPSEEK_API_KEY:?DEEPSEEK_API_KEY is not set}"

MODE="${MODE:-offload}"
MODEL="${MODEL:-deepseek-v4-flash}"
USER_MODEL="${USER_MODEL:-$MODEL}"
TAU_ENV="${TAU_ENV:-retail}"
TASK_SPLIT="${TASK_SPLIT:-test}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-4}"
LOG_DIR="${LOG_DIR:-benchmarks/tau_bench/results/$MODE}"

cd "$(dirname "$0")/../.."
uv run --group bench python benchmarks/tau_bench/run.py \
    --mode "$MODE" \
    --env "$TAU_ENV" \
    --task-split "$TASK_SPLIT" \
    --agent-strategy tool-calling \
    --model "$MODEL" \
    --model-provider deepseek \
    --user-model "$USER_MODEL" \
    --user-model-provider deepseek \
    --max-concurrency "$MAX_CONCURRENCY" \
    --log-dir "$LOG_DIR" \
    "$@"
