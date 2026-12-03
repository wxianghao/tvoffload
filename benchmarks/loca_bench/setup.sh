#!/usr/bin/env bash
# Usage: benchmarks/loca_bench/setup.sh
# Clones LOCA-bench at the pinned commit next to this script and prepares what its MCP servers
# need. The Python dependencies are in the loca group (uv run --group loca).
set -euo pipefail

LOCA_REPO="https://github.com/hkust-nlp/LOCA-bench.git"
LOCA_COMMIT="8b6fac49d9edd92922593e703b74ea255357c3ec"
DIR="$(cd "$(dirname "$0")" && pwd)/LOCA-bench"

if [ ! -d "$DIR/.git" ]; then
    git clone "$LOCA_REPO" "$DIR"
fi
git -C "$DIR" fetch --quiet origin
git -C "$DIR" checkout --quiet "$LOCA_COMMIT"

# Servers under mcp_convert run in their own uv project (uv --directory mcp_convert run python ...).
# They use the decorators of mcp 1.x's low-level Server, which the project does not pin; uv run
# keeps the locked version since it still satisfies the project's mcp>=1.9.0
uv --directory "$DIR/mcp_convert" lock --quiet --upgrade-package 'mcp<2'
uv --directory "$DIR/mcp_convert" sync --quiet

# The filesystem and memory servers run through npx
if ! command -v npx >/dev/null; then
    echo "npx not found: install Node.js, e.g. brew install node" >&2
    exit 1
fi
npm cache add --silent @modelcontextprotocol/server-filesystem @modelcontextprotocol/server-memory

# The python_execute and terminal servers run in this image (loca_env.sandboxed)
docker build --quiet --tag tvoffload-loca-sandbox "$(dirname "$DIR")/sandbox"

echo "LOCA-bench ready at $DIR"
