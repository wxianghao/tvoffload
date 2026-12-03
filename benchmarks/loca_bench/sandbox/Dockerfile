# Sandbox of LOCA's code-running MCP servers (python_execute and terminal).
# loca_env runs them in this image with only the task's agent_workspace mounted and no
# network, so agent code cannot reach the mock databases next to the workspace.
FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends tree file procps zip unzip less \
    && rm -rf /var/lib/apt/lists/*

# The servers: fastmcp of mcp 1.x as in the loca group, and the terminal server of uvx.
# uv runs the agent's code (python_execute calls `uv run --directory <workspace> <file>`)
RUN pip install --no-cache-dir "fastmcp==2.14.7" "mcp==1.30.0" "cli-mcp-server==0.2.5" \
    "uv==0.13.9"

# Libraries the agent's code may import
RUN pip install --no-cache-dir pandas numpy openpyxl xlrd pillow reportlab pypdf pyyaml \
    python-dateutil tabulate

# Code runs as the host user, whose HOME does not exist in the image
ENV HOME=/tmp UV_CACHE_DIR=/tmp/uv-cache UV_PYTHON_DOWNLOADS=never UV_OFFLINE=1 \
    FASTMCP_SHOW_CLI_BANNER=false
