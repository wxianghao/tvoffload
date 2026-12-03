import asyncio
import inspect
import json
import math
import os
import time
import uuid

import litellm
import requests
from gem.tools.mcp_tool import MCPTool, _run_async
from inference import run_react
from inference.common.output_io import build_task_workspace, write_json_file
from metrics import STATS_FILE, TOOL_FIELDS, USAGE_FIELDS
from tvclient import Sandbox, ToolCall, TvcacheToolExecutor

from tvoffload.mcp import MCPOffload

# tvoffload.mcp settings of the offload mode, in chars
OFFLOAD_THRESHOLD_CHARS = int(os.getenv("TVOFFLOAD_MCP_THRESHOLD_CHARS", "20000"))
EXCERPT_CHARS = int(os.getenv("TVOFFLOAD_MCP_EXCERPT_CHARS", "2000"))
FETCH_CHARS = int(os.getenv("TVOFFLOAD_MCP_FETCH_CHARS", "8000"))

# MCPOffload.fetch as the one tool the offload mode adds
FETCH_TOOL_INFO = {
    "type": "function",
    "function": {
        "name": "tvoffload_fetch",
        "description": (
            "Fetch from a tool output offloaded as a tvoffload ref. path is a JSON "
            "pointer into it such as /items/0 (a text output is an array of lines), "
            "start skips items, keys or chars as a <...> marker says, pattern searches "
            "keys and values under path by regex instead."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "ref": {"type": "string"},
                "path": {"type": "string"},
                "start": {"type": "integer"},
                "pattern": {"type": "string"},
            },
            "required": ["ref"],
        },
    },
}
FETCH_TOOL = FETCH_TOOL_INFO["function"]["name"]
FETCH_COMMENT = f"Fetch them with {FETCH_TOOL}."

# LLMLingua-2 settings of the compressed mode, which compresses the outputs offload
# would offload (over OFFLOAD_THRESHOLD_CHARS) in place instead
LLMLINGUA_MODEL = os.getenv(
    "TVOFFLOAD_LLMLINGUA_MODEL", "microsoft/llmlingua-2-xlm-roberta-large-meetingbank"
)
LLMLINGUA_RATE = float(os.getenv("TVOFFLOAD_LLMLINGUA_RATE", "0.33"))
# Kept whatever their score: JSON structure, line breaks and the parts of addresses
LLMLINGUA_FORCE_TOKENS = ["\n", "{", "}", "[", "]", ":", ",", '"', "@", "."]
# Prefixes LOCA's MCPTool gives the text of a failed call
ERROR_PREFIXES = ("[Tool execution error", "[Tool execution failed")

# Image of benchmarks/loca_bench/sandbox, for the MCP servers that run the agent's code
SANDBOX_IMAGE = "tvoffload-loca-sandbox"
SANDBOXED_TYPES = {"python_execute", "terminal"}
# Where python_execute's server script is mounted in the sandbox
SANDBOX_SCRIPT = "/opt/tvoffload/python_execute.py"

# Taken before run.py points run_react.run_single_task at run_task
run_single_task = run_react.run_single_task
make_api_request = run_react.make_aihubmix_api_request
setup_mcp_servers = run_react.setup_mcp_servers


class LocaToolCall(ToolCall):
    """MCP servers keep their state in the task workspace, so every call is stateful"""

    def __init__(self, name: str, arguments: dict):
        self.name = name
        self.arguments = arguments

    def to_dict(self) -> dict:
        return {"name": self.name, "arguments": self.arguments}


class LiveSandbox(Sandbox):
    """The task's running MCP servers as the sandbox of a rollout.

    LOCA's evaluator reads the workspace these servers write to, so calls cannot run
    in a copy. Each rollout has its own TVCache task and snapshots are off, so the
    executor starts this sandbox once and runs every call in it, in order.
    """

    tool: TvcacheMCPTool

    async def start(self) -> None:
        self.env_id = f"live-{self.task_name}"

    async def fork(self) -> LiveSandbox:
        raise NotImplementedError(
            "the live MCP servers of a task cannot be snapshotted"
        )

    async def execute(self, tool_call: LocaToolCall) -> str:
        # MCPTool runs its calls on its own event loop, which must not be running here.
        # call_mcp returns errors instead of raising: after a raise the executor would
        # replay the whole history in a fresh sandbox, which here means on the same servers.
        call = await asyncio.to_thread(
            self.tool.call_mcp, tool_call.name, tool_call.arguments
        )
        return json.dumps(call)

    async def stop(self) -> None:
        """LOCA closes the servers after the task"""


class TrackedMCPTool(MCPTool):
    """The stock MCP tool that also counts tool calls and output sizes"""

    def __init__(self, *args, **kwargs):
        self.stats = dict.fromkeys(TOOL_FIELDS, 0)
        super().__init__(*args, **kwargs)

    def execute_tool(self, tool_name: str, parameters: dict, tool_call_id: str):
        result = super().execute_tool(tool_name, parameters, tool_call_id)
        if result[0]:
            self.count(result[2], result[2])
        return result

    def count(self, raw: str, observation: str) -> None:
        self.stats["tool_calls"] += 1
        self.stats["raw_chars"] += len(raw)
        self.stats["returned_chars"] += len(observation)


class TvcacheMCPTool(TrackedMCPTool):
    """Calls go through TVCache, outputs are returned unchanged.

    TVCache keeps each call's MCP CallToolResult next to the text the model sees.
    host, port and task_name are set on a subclass made per task by run_task.
    """

    host: str
    port: int
    task_name: str

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.loop = asyncio.new_event_loop()
        self.executor = TvcacheToolExecutor(
            type("LiveSandbox", (LiveSandbox,), {"tool": self}),
            LocaToolCall,
            self.task_name,
            self.host,
            self.port,
            adaptive=False,
            fixed_threshold_seconds=math.inf,
        )
        self.loop.run_until_complete(self.executor.client.connect())
        self.history: list[LocaToolCall] = []

    def execute_tool(self, tool_name: str, parameters: dict, tool_call_id: str):
        self.history.append(LocaToolCall(tool_name, parameters))
        call, observation = self.loop.run_until_complete(self.run_tool())
        if call["parsed"]:
            self.count(call["observation"], observation)
        return call["parsed"], call["error"], observation, call["name"], tool_call_id

    async def run_tool(self) -> tuple[dict, str]:
        """The call as LiveSandbox returned it and the output the model sees"""
        call = json.loads(await self.executor.lookup_or_execute(self.history))
        return call, call["observation"]

    def call_mcp(self, name: str, arguments: dict) -> dict:
        """MCPTool.execute_tool that also keeps the CallToolResult, in MCP's JSON form"""
        call = {"parsed": True, "error": True, "name": name, "result": None}
        if name not in {tool["name"] for tool in self.get_available_tools()}:
            return {**call, "parsed": False, "observation": f"Tool '{name}' not found."}
        try:
            result = _run_async(self.call_with_retries(name, arguments))
        except Exception as e:
            return {**call, "observation": f"[Tool execution failed: {e}]"}
        observation = loca_observation(result)
        return {
            **call,
            "error": observation.startswith(ERROR_PREFIXES),
            "observation": observation,
            "result": mcp_result(result),
        }

    async def call_with_retries(self, name: str, arguments: dict):
        """fastmcp CallToolResult, retried on a new client like MCPTool does"""
        for attempt in range(self.max_retries):
            try:
                if attempt:
                    self.client = self._create_client(
                        self._log_handler,
                        self._progress_handler,
                        self._sampling_handler,
                        self.execution_timeout,
                    )
                async with self.client:
                    return await self.client.call_tool(
                        name,
                        arguments,
                        timeout=self.execution_timeout,
                        raise_on_error=False,
                    )
            except Exception:
                if attempt == self.max_retries - 1:
                    raise
                await asyncio.sleep(self.delay_between_retries)

    def close(self) -> None:
        if getattr(self, "executor", None) is not None:
            self.loop.run_until_complete(self.executor.close())
            self.executor = None
            self.loop.close()
        super().close()


class OffloadMCPTool(TvcacheMCPTool):
    """TVCache plus tvoffload.mcp, the model fetches offloaded outputs with FETCH_TOOL"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.offload = MCPOffload(
            FETCH_COMMENT,
            OFFLOAD_THRESHOLD_CHARS,
            EXCERPT_CHARS,
            FETCH_CHARS,
            load=self.load,
        )

    def get_tool_function(self) -> list[dict]:
        functions = super().get_tool_function()
        if any(f["function"]["name"] == FETCH_TOOL for f in functions):
            raise ValueError(f"an MCP server already has a tool named {FETCH_TOOL}")
        return [*functions, FETCH_TOOL_INFO]

    def execute_tool(self, tool_name: str, parameters: dict, tool_call_id: str):
        if tool_name != FETCH_TOOL:
            return super().execute_tool(tool_name, parameters, tool_call_id)
        try:
            result = self.loop.run_until_complete(self.offload.fetch(**parameters))
        except TypeError as e:
            result = {
                "content": [{"type": "text", "text": f"Error: {e}"}],
                "isError": True,
            }
        observation = text_of(result)
        self.stats["fetch_calls"] += 1
        self.stats["fetch_chars"] += len(observation)
        return True, bool(result.get("isError")), observation, tool_name, tool_call_id

    async def run_tool(self) -> tuple[dict, str]:
        call, observation = await super().run_tool()
        if call["result"] is None:
            return call, observation
        excerpt = self.offload.offload(call["result"], key=cache_path(self.history))
        if excerpt is None:
            return call, observation
        self.stats["offloaded"] += 1
        return call, text_of(excerpt)

    async def load(self, key: list[str]) -> dict | None:
        """CallToolResult of the call at key in TVCache"""
        async with await self.executor.client.find(self.task_name, key) as found:
            return found.value and json.loads(found.value)["result"]


class CompressedMCPTool(TvcacheMCPTool):
    """TVCache plus LLMLingua-2: long outputs are compressed in place, with nothing to
    fetch back, the context compression that offload is compared with"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Numbers of the tool calls, from 1, whose output was compressed
        self.stats["compressed_tool_calls"] = []

    async def run_tool(self) -> tuple[dict, str]:
        call, observation = await super().run_tool()
        if call["error"] or len(observation) <= OFFLOAD_THRESHOLD_CHARS:
            return call, observation
        start = time.perf_counter()
        compressed = await asyncio.to_thread(compress, observation)
        self.stats["compressed"] += 1
        self.stats["compress_seconds"] += time.perf_counter() - start
        self.stats["compressed_tool_calls"].append(len(self.history))
        return call, compressed


# One LLMLingua-2 model per worker process, loaded on first use
_compressor = None


def compress(text: str) -> str:
    global _compressor
    if _compressor is None:
        import torch
        from llmlingua import PromptCompressor

        device = (
            "mps"
            if torch.backends.mps.is_available()
            else "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )
        _compressor = PromptCompressor(
            model_name=LLMLINGUA_MODEL, use_llmlingua2=True, device_map=device
        )
    return _compressor.compress_prompt(
        text,
        rate=LLMLINGUA_RATE,
        force_tokens=LLMLINGUA_FORCE_TOKENS,
        force_reserve_digit=True,
        drop_consecutive=True,
    )["compressed_prompt"]


def cache_path(history: list[LocaToolCall]) -> list[str]:
    """TVCache key of the last call, every LOCA call is stateful"""
    return [call.serialize() for call in history]


def text_of(result: dict) -> str:
    """Text the model sees of an MCP CallToolResult"""
    return "\n".join(
        block["text"] for block in result.get("content") or [] if "text" in block
    )


def loca_observation(result) -> str:
    """The text MCPTool._async_execute_tool makes of a fastmcp CallToolResult"""
    if result.is_error:
        texts = [c.text if hasattr(c, "text") else str(c) for c in result.content]
        return f"[Tool execution error: {' '.join(texts)}]"
    if result.data is not None:
        return str(result.data)
    if result.content:
        parts = []
        for content in result.content:
            if hasattr(content, "text"):
                parts.append(content.text)
            elif hasattr(content, "data"):
                parts.append(f"Binary data: {len(content.data)} bytes")
            else:
                parts.append(str(content))
        return "\n".join(parts)
    return "Tool execution completed with no output"


def mcp_result(result) -> dict:
    """A fastmcp CallToolResult as MCP's JSON-RPC CallToolResult"""
    out = {
        "content": [
            c.model_dump(mode="json", by_alias=True, exclude_none=True)
            for c in result.content
        ]
    }
    if result.structured_content is not None:
        out["structuredContent"] = result.structured_content
    if result.is_error:
        out["isError"] = True
    return out


MODES = {
    "baseline": TrackedMCPTool,
    "tvcache": TvcacheMCPTool,
    "offload": OffloadMCPTool,
    "compressed": CompressedMCPTool,
}


class Usage:
    """Token usage and cost of every model call of a task"""

    def __init__(self, cost_model: str):
        self.cost_model = cost_model
        self.counts = {
            **dict.fromkeys(USAGE_FIELDS, 0),
            "max_prompt_tokens": 0,
            "per_call": [],
        }

    def tracked(self, request):
        def wrapper(*args, **kwargs):
            response = request(*args, **kwargs)
            usage = (response.get("raw_response") or {}).get("usage")
            if usage:
                self.record(usage)
            return response

        return wrapper

    def record(self, usage: dict) -> None:
        prompt = usage.get("prompt_tokens") or 0
        completion = usage.get("completion_tokens") or 0
        cached = (
            (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            or usage.get("prompt_cache_hit_tokens")
            or 0
        )
        call = {
            "prompt_tokens": prompt,
            "cached_tokens": cached,
            "completion_tokens": completion,
            "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get(
                "reasoning_tokens"
            )
            or 0,
            "cost": self.cost(prompt, completion, cached),
        }
        self.counts["calls"] += 1
        for field, value in call.items():
            self.counts[field] += value
        self.counts["max_prompt_tokens"] = max(self.counts["max_prompt_tokens"], prompt)
        # Each call in order, for per-step curves
        self.counts["per_call"].append(call)

    def cost(self, prompt: int, completion: int, cached: int) -> float:
        try:
            return sum(
                litellm.cost_per_token(
                    model=self.cost_model,
                    prompt_tokens=prompt,
                    completion_tokens=completion,
                    cache_read_input_tokens=cached,
                )
            )
        except Exception:
            # litellm has no price for the model
            return 0.0


def sandboxed_setup(mcp_configs: dict, task_workspace, agent_workspace) -> dict:
    """setup_mcp_servers with the servers that run the agent's code in SANDBOX_IMAGE.

    LOCA runs them on this machine, where the agent's code can read and write the mock
    databases of the other servers next to the workspace.
    """
    config = setup_mcp_servers(mcp_configs, task_workspace, agent_workspace)
    for name, server in config["mcpServers"].items():
        kind = mcp_configs[name].get("type")
        if kind in SANDBOXED_TYPES:
            config["mcpServers"][name] = sandboxed(server, kind, str(agent_workspace))
    return config


def sandboxed(server: dict, kind: str, workspace: str) -> dict:
    """Stdio config that runs a server in SANDBOX_IMAGE with no network and only the
    workspace mounted, at its own path so the paths of the task stay the same"""
    args = [
        "run",
        "--rm",
        "-i",
        "--init",
        "--network=none",
        f"--user={os.getuid()}:{os.getgid()}",
        f"--label={SANDBOX_IMAGE}",
        f"--volume={workspace}:{workspace}",
        f"--workdir={workspace}",
    ]
    args += [f"--env={key}={value}" for key, value in (server.get("env") or {}).items()]
    if kind == "python_execute":
        # python <script> --workspace <workspace>
        script, *rest = server["args"]
        args += [f"--volume={script}:{SANDBOX_SCRIPT}:ro", SANDBOX_IMAGE]
        args += ["python", SANDBOX_SCRIPT, *rest]
    else:
        # uvx cli-mcp-server, installed in the image
        args += [SANDBOX_IMAGE, *server["args"]]
    return {"command": "docker", "args": args}


class TimeoutRequests:
    """The requests module as run_react sees it, posting with the run's --timeout.

    LOCA passes --timeout down to run_single_task but posts every model call with a
    fixed timeout=60, which long thinking responses over a large context can exceed.
    """

    def __init__(self, timeout: float):
        self.timeout = timeout

    def post(self, *args, **kwargs) -> requests.Response:
        return requests.post(*args, **{**kwargs, "timeout": self.timeout})

    def __getattr__(self, name: str):
        return getattr(requests, name)


def run_task(
    mode: str,
    host: str,
    port: int,
    cost_model: str | None,
    states: dict[tuple[str, int], int],
    *args,
):
    """run_single_task with the MCP tool of mode, writes STATS_FILE into the task's state dir.

    states maps (task, seed) to the state number in the full config. LOCA numbers the
    states of a run from 0, so a run of some states would reuse the dirs of others.
    """
    bound = inspect.signature(run_single_task).bind(*args)
    task = bound.arguments
    task["run_id"] = states.get(
        (task["config_name"], task["env_params"].get("seed")), task["run_id"]
    )
    args = bound.args
    workspace = build_task_workspace(
        task["base_task_dir"], task["config_name"], task["config_id"], task["run_id"]
    )
    label = f"{task['config_name']}-state{task['run_id']}"
    tool_class = type(
        MODES[mode].__name__,
        (MODES[mode],),
        # Its own TVCache task: tools run on this rollout's servers, see LiveSandbox
        {
            "host": host,
            "port": port,
            "task_name": f"loca-{label}-{uuid.uuid4().hex[:8]}",
        },
    )
    tools = []

    def make_tool(*tool_args, **tool_kwargs):
        tool = tool_class(*tool_args, **tool_kwargs)
        tools.append(tool)
        return tool

    usage = Usage(cost_model or task["model"])
    # run_single_task builds its tool as MCPTool(...); the ptc strategy builds another class
    run_react.MCPTool = make_tool
    run_react.setup_mcp_servers = sandboxed_setup
    run_react.make_aihubmix_api_request = usage.tracked(make_api_request)
    run_react.requests = TimeoutRequests(task["timeout"])
    result = run_single_task(*args)
    stats = {
        "mode": mode,
        "sandbox": True,
        "usage": usage.counts,
        "tools": tools[-1].stats if tools else dict.fromkeys(TOOL_FIELDS, 0),
    }
    write_json_file(workspace / STATS_FILE, stats)
    return result
