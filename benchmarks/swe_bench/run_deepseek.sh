#!/usr/bin/env bash
# Usage: [MODE=baseline|tvcache|offload] benchmarks/swe_bench/run_deepseek.sh [extra mini-SWE-agent flags, e.g. --slice 0:10]
set -euo pipefail

: "${DEEPSEEK_API_KEY:?DEEPSEEK_API_KEY is not set}"

MODE="${MODE:-offload}"
MODEL="${MODEL:-deepseek/deepseek-v4-flash}"
SUBSET="${SUBSET:-verified}"
WORKERS="${WORKERS:-4}"
IMAGE_ARCH="${IMAGE_ARCH:-x86_64}"
TVCACHE_HOST="${TVCACHE_HOST:-127.0.0.1}"
TVCACHE_PORT="${TVCACHE_PORT:-7878}"
# none keeps the agent from looking up upstream fixes, bridge allows network access
NETWORK="${NETWORK:-none}"
OUTPUT="${OUTPUT:-benchmarks/swe_bench/results/$MODE}"
# mini-SWE-agent elides outputs over 10000 chars, so offload before that
export TVOFFLOAD_OFFLOAD_THRESHOLD_CHARS="${TVOFFLOAD_OFFLOAD_THRESHOLD_CHARS:-10000}"

cd "$(dirname "$0")/../.."
uv run --group swe python benchmarks/swe_bench/run.py \
    --mode "$MODE" \
    --subset "$SUBSET" \
    --split test \
    -m "$MODEL" \
    -w "$WORKERS" \
    -o "$OUTPUT" \
    -c swebench \
    -c "environment.image_arch=$IMAGE_ARCH" \
    -c "environment.tvcache_host=$TVCACHE_HOST" \
    -c "environment.tvcache_port=$TVCACHE_PORT" \
    -c "environment.network=$NETWORK" \
    "$@"
