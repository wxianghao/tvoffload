import asyncio
import json
import os
import tempfile
import uuid
from contextlib import suppress

from tau_bench.envs.base import Env
from tau_bench.types import Action, EnvInfo, EnvResetResponse, EnvResponse
from tvclient import Sandbox, ToolCall, TvcacheToolExecutor

from tvoffload import OffloadExecutor

SNAPSHOT_DIR = os.getenv(
    "TVOFFLOAD_TAU_SNAPSHOT_DIR",
    os.path.join(tempfile.gettempdir(), "tvoffload-tau-snapshots"),
)
READ_ONLY_PREFIXES = ("get_", "find_", "list_", "search_")
READ_ONLY_TOOLS = {"calculate", "think", "transfer_to_human_agents"}

FETCH_TOOL_INFO = {
    "type": "function",
    "function": {
        "name": "fetch",
        "description": "Read lines of a text tool output that was offloaded as a tvoffload ref.",
        "parameters": {
            "type": "object",
            "properties": {
                "ref": {
                    "type": "string",
                    "description": "The ref in a tvoffload response, such as 'out-1'.",
                },
                "start_line": {
                    "type": "integer",
                    "description": "The first line to read, counted from 0.",
                },
                "num_lines": {
                    "type": "integer",
                    "description": "The number of lines to read.",
                },
            },
            "required": ["ref", "start_line", "num_lines"],
        },
    },
}
FETCH_JSON_TOOL_INFO = {
    "type": "function",
    "function": {
        "name": "fetch_json",
        "description": "Read part of a JSON tool output that was offloaded as a tvoffload ref.",
        "parameters": {
            "type": "object",
            "properties": {
                "ref": {
                    "type": "string",
                    "description": "The ref in a tvoffload response, such as 'out-1'.",
                },
                "path": {
                    "type": "string",
                    "description": "JSON pointer of the part to read, such as '/variants/0'. Empty for the whole output.",
                },
                "start": {
                    "type": "integer",
                    "description": "Skip this many items, keys or chars of the part, as given by a <...> marker.",
                },
            },
            "required": ["ref", "path"],
        },
    },
}
EXCERPT_TOOL_INFO = {
    "type": "function",
    "function": {
        "name": "excerpt",
        "description": "Show another excerpt of a tool output that was offloaded as a tvoffload ref.",
        "parameters": {
            "type": "object",
            "properties": {
                "ref": {
                    "type": "string",
                    "description": "The ref in a tvoffload response, such as 'out-1'.",
                },
                "strategy": {
                    "type": "string",
                    "description": "One of the strategies listed in the tvoffload response, "
                    "such as 'tail', 'outline' for code or 'errors' for logs.",
                },
                "max_lines": {
                    "type": "integer",
                    "description": "Most lines to show, default as in the tvoffload response budget.",
                },
                "max_chars": {
                    "type": "integer",
                    "description": "Most chars to show, default as in the tvoffload response budget.",
                },
            },
            "required": ["ref", "strategy"],
        },
    },
}
GREP_TOOL_INFO = {
    "type": "function",
    "function": {
        "name": "grep",
        "description": "Search a tool output that was offloaded as a tvoffload ref by regex: "
        "lines of a text output, keys and values of a JSON output.",
        "parameters": {
            "type": "object",
            "properties": {
                "ref": {
                    "type": "string",
                    "description": "The ref in a tvoffload response, such as 'out-1'.",
                },
                "pattern": {
                    "type": "string",
                    "description": "A Python regular expression, such as '(?i)error'.",
                },
                "start": {
                    "type": "integer",
                    "description": "Skip this many matches, as given by next_start.",
                },
            },
            "required": ["ref", "pattern"],
        },
    },
}
FETCH_TOOLS = {"fetch", "fetch_json", "excerpt", "grep"}
TOOL_FIELDS = (
    "tool_calls",
    "offloaded",
    "fetch_calls",
    "raw_chars",
    "returned_chars",
    "fetch_chars",
)


class TauToolCall(ToolCall):
    def __init__(self, name: str, kwargs: dict):
        self.name = name
        self.kwargs = kwargs

    def to_dict(self) -> dict:
        return {"name": self.name, "kwargs": self.kwargs}

    def will_mutate_state(self) -> bool:
        return not (
            self.name in READ_ONLY_TOOLS or self.name.startswith(READ_ONLY_PREFIXES)
        )


class TauSandbox(Sandbox):
    """tau-bench database as a sandbox, snapshots are json files on disk"""

    env: Env

    def __init__(self, task_name: str, env_id: str | None = None):
        super().__init__(task_name, env_id)
        self.data = None

    async def start(self) -> None:
        if self.env_id is None:
            self.data = self.env.data_load_func()
        else:
            with open(snapshot_path(self.env_id)) as f:
                self.data = json.load(f)
        self.env_id = f"live-{uuid.uuid4().hex}"

    async def fork(self) -> TauSandbox:
        snapshot_id = uuid.uuid4().hex
        os.makedirs(SNAPSHOT_DIR, exist_ok=True)
        with open(snapshot_path(snapshot_id), "w") as f:
            json.dump(self.data, f)
        return type(self)(self.task_name, snapshot_id)

    async def execute(self, tool_call: TauToolCall) -> str:
        # Same error handling as Env.step
        try:
            tool = self.env.tools_map[tool_call.name]
            return tool.invoke(data=self.data, **tool_call.kwargs)
        except Exception as e:
            return f"Error: {e}"

    async def stop(self) -> None:
        self.data = None
        with suppress(FileNotFoundError):
            os.remove(snapshot_path(self.env_id))


class TrackedEnv:
    """Pass a tau-bench Env through and count its tool calls and output sizes.

    A wrapper instead of a patched env.step, since calculate_reward replays the
    ground truth actions through env.step.
    """

    def __init__(self, env: Env):
        self.env = env
        self.tools_info = env.tools_info
        self.stats = dict.fromkeys(TOOL_FIELDS, 0)

    def __getattr__(self, name: str):
        return getattr(self.env, name)

    def reset(self, task_index: int | None = None) -> EnvResetResponse:
        self.stats = dict.fromkeys(TOOL_FIELDS, 0)
        return self.env.reset(task_index)

    def step(self, action: Action) -> EnvResponse:
        response = self.env.step(action)
        if action.name in self.env.tools_map:
            self.stats["tool_calls"] += 1
            self.stats["raw_chars"] += len(response.observation)
            response.observation = self.observe(action, response.observation)
            self.stats["returned_chars"] += len(response.observation)
        return response

    def observe(self, action: Action, output: str) -> str:
        """Observation the model sees for a tool call that env.step ran"""
        return output


class OffloadEnv(TrackedEnv):
    """Wrap a tau-bench Env so that tool outputs go through tvoffload.

    Tool calls still run on the local Env, which keeps env.data and the reward
    logic unchanged; only the observation is replaced.
    """

    def __init__(self, env: Env, name: str, host: str, port: int):
        super().__init__(env)
        self.name = name
        self.host = host
        self.port = port
        self.tools_info = env.tools_info + [
            FETCH_TOOL_INFO,
            FETCH_JSON_TOOL_INFO,
            EXCERPT_TOOL_INFO,
            GREP_TOOL_INFO,
        ]
        self.sandbox_class = type("TauSandbox", (TauSandbox,), {"env": env})
        self.loop = asyncio.new_event_loop()
        self.executor: TvcacheToolExecutor | None = None
        self.offload: OffloadExecutor | None = None
        self.history: list[TauToolCall] = []

    def reset(self, task_index: int | None = None) -> EnvResetResponse:
        response = super().reset(task_index)
        if self.executor is not None:
            self.loop.run_until_complete(self.executor.close())
        self.executor = TvcacheToolExecutor(
            self.sandbox_class,
            TauToolCall,
            f"tau-{self.name}-{self.env.task_index}",
            self.host,
            self.port,
        )
        self.loop.run_until_complete(self.executor.client.connect())
        self.offload = OffloadExecutor(self.executor)
        self.history = []
        return response

    def step(self, action: Action) -> EnvResponse:
        if action.name not in FETCH_TOOLS:
            return super().step(action)
        observation = self.fetch(action.name, action.kwargs)
        self.stats["fetch_calls"] += 1
        self.stats["fetch_chars"] += len(observation)
        return EnvResponse(
            observation=observation,
            reward=0,
            done=False,
            info=EnvInfo(task=self.env.task, source=action.name),
        )

    def observe(self, action: Action, output: str) -> str:
        self.history.append(TauToolCall(action.name, action.kwargs))
        refs = len(self.offload.refs)
        observation = self.loop.run_until_complete(self.offload.run_tool(self.history))
        self.stats["offloaded"] += len(self.offload.refs) - refs
        return observation

    def fetch(self, name: str, kwargs: dict) -> str:
        try:
            return self.loop.run_until_complete(getattr(self.offload, name)(**kwargs))
        except TypeError as e:
            return f"Error: {e}"

    def close(self) -> None:
        if self.executor is not None:
            self.loop.run_until_complete(self.executor.close())
            self.executor = None
        self.loop.close()


def snapshot_path(snapshot_id: str) -> str:
    return os.path.join(SNAPSHOT_DIR, f"{snapshot_id}.json")
