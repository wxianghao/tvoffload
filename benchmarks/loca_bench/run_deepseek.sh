#!/usr/bin/env bash
# Usage: [MODE=baseline|tvcache|offload|compressed] benchmarks/loca_bench/run_deepseek.sh [extra run.py / loca run flags, e.g. --tasks CanvasListTestS2LEnv --states 0 1]
# Run benchmarks/loca_bench/setup.sh once first; tvcache, offload and compressed need a TVCache server
set -euo pipefail

: "${DEEPSEEK_API_KEY:?DEEPSEEK_API_KEY is not set}"

MODE="${MODE:-offload}"
MODEL="${MODEL:-deepseek-v4-flash}"
# One of LOCA-bench/task-configs, final_<N>k_set_config.json sets the environment description length
CONFIG="${CONFIG:-final_8k_set_config.json}"
WORKERS="${WORKERS:-4}"
# Seconds to wait for a model response (loca run --timeout, applied by loca_env.TimeoutRequests)
TIMEOUT="${TIMEOUT:-600}"
TVCACHE_HOST="${TVCACHE_HOST:-127.0.0.1}"
TVCACHE_PORT="${TVCACHE_PORT:-7878}"
OUTPUT="${OUTPUT:-benchmarks/loca_bench/results/$MODE}"
# LOCA calls an OpenAI-compatible chat completions endpoint
export LOCA_OPENAI_API_KEY="$DEEPSEEK_API_KEY"
export LOCA_OPENAI_BASE_URL="${LOCA_OPENAI_BASE_URL:-https://api.deepseek.com}"

cd "$(dirname "$0")/../.."
uv run --group loca python benchmarks/loca_bench/run.py \
    --mode "$MODE" \
    --tvcache-host "$TVCACHE_HOST" \
    --tvcache-port "$TVCACHE_PORT" \
    --cost-model "deepseek/$MODEL" \
    -c "benchmarks/loca_bench/LOCA-bench/task-configs/$CONFIG" \
    -m "$MODEL" \
    --max-workers "$WORKERS" \
    --timeout "$TIMEOUT" \
    -o "$OUTPUT" \
    "$@"
