#!/usr/bin/env bash
# Usage: [MODE=...] benchmarks/swe_bench/evaluate.sh [extra swebench eval flags, e.g. --task-repo <path> on arm64]
set -euo pipefail

MODE="${MODE:-offload}"
SUBSET="${SUBSET:-verified}"
WORKERS="${WORKERS:-4}"
OUTPUT="${OUTPUT:-benchmarks/swe_bench/results/$MODE}"
# swebench reuses cached results of a run id, change it to re-evaluate new predictions
RUN_ID="${RUN_ID:-swe-$MODE}"

cd "$(dirname "$0")/../.."
ROOT="$(pwd)"
# swebench writes logs/ into the current directory
cd "$OUTPUT"
uv run --project "$ROOT" --group swe swebench eval "$SUBSET" \
    -p preds.json \
    --run-id "$RUN_ID" \
    -j "$WORKERS" \
    "$@"
