# TVOffload: Offloading Tool Outputs from the Context Window into TVCache

TVOffload keeps long outputs of tool calls in the tool-value cache and gets them on demand. It has two mechanisms to keep the agent's context window from overflowing:
* **excerpt**: When the agent invokes a tool call, TVOffload provides a "summary" of the output and a reference to the full output to the agent.
* **fetch**: The agent can fetch a piece of information on demand via a reference to the tool output and the range/path to the information it wants to fetch.

<p align="center">
  <img src="images/cost_correct_by_state.png" alt="Cost per correct run" width="49%">
  <img src="images/accuracy_by_state.png" alt="Accuracy" width="49%">
  <br>
  <sub>Cost and accuracy on LOCA-bench ApplyPhDEmail</sub>
  <br>
  <sub><b>Baseline</b>: full tool outputs · <b>Offload</b>: TVOffload's excerpt and fetch · <b>Compressed</b>: long outputs compressed by LLMLingua-2</sub>
</p>

## Design

TVOffload builds on the [TVCache](https://github.com/abhivijay96/tvcache-rust) client ([tvclient](https://github.com/abhivijay96/tvclient)), which caches the outputs of previously executed tool calls. Rather than feeding the full output of a tool call into the agent, TVOffload returns an excerpt of the output and provides a fetch interface for retrieving further details.

![TVOffload architecture](images/architecture.png)

1. **Call**: Tool calls go through TVOffload to the TVCache client.
2. **Cache**: TVCache returns the stored output on a hit, and runs the tool in the sandbox on a miss.
3. **Excerpt**: An output longer than the threshold is replaced by a short excerpt and a ref. The full output stays in TVCache.
4. **Fetch**: The agent reads more of the full output by its ref. If the local copy is gone, TVOffload refetches it from the TVCache server.

![Excerpt and fetch on an MCP tool output](images/excerpt_fetch.png)

The excerpt keeps the upper levels of a JSON output and cuts the deeper ones. Each omitted part is marked with the `path` and `start` that fetch it. A text output is read as an array of lines.

## Installation

From the repository root:
```bash
uv pip install -e .
```

TVOffload needs a running [TVCache server](https://github.com/abhivijay96/tvcache-rust), which listens on port 7878:
```bash
git clone https://github.com/abhivijay96/tvcache-rust.git
cd tvcache-rust && cargo run
```

## Usage

`MCPOffload` works on MCP `CallToolResult`s:
```python
from tvoffload.mcp import MCPOffload

offload = MCPOffload(
    comment="Fetch them with tvoffload_fetch.",  # tells the model how to fetch
    threshold=20000,  # outputs longer than this are offloaded
    excerpt=2000,  # size of an excerpt
    page=8000,  # maximum size of a fetch
    load=load,  # async key -> CallToolResult, refetches from TVCache
)

excerpt = offload.offload(result, key=key)  # None if the result is short enough
if excerpt is not None:
    result = excerpt  # the model sees the excerpt and a ref

# The model's fetch tool call
part = await offload.fetch(ref="out-1", path="/emails/1")
part = await offload.fetch(ref="out-1", path="/emails", pattern="PhD")
```

`tvoffload.OffloadExecutor` does the same for plain text tool outputs.

### Benchmarks

| Benchmark | Run |
|---|---|
| [LOCA-bench](https://github.com/hkust-nlp/LOCA-bench) | `benchmarks/loca_bench/setup.sh` once, then `MODE=offload CONFIG=final_128k_set_config.json benchmarks/loca_bench/run_deepseek.sh` |
| τ-bench | `MODE=offload benchmarks/tau_bench/run_deepseek.sh` |
| SWE-bench | `MODE=offload benchmarks/swe_bench/run_deepseek.sh`, then `benchmarks/swe_bench/evaluate.sh` |

All of them need `DEEPSEEK_API_KEY` to be set. `MODE=baseline` runs without TVOffload. LOCA-bench also has `MODE=compressed`, which compresses long outputs with LLMLingua-2 instead.
