import asyncio
import json
import os
import shlex
import subprocess
import uuid

from minisweagent.environments.docker import DockerEnvironment, DockerEnvironmentConfig
from minisweagent.utils.serialize import recursive_merge
from tvclient import Sandbox, ToolCall, TvcacheToolExecutor

from tvoffload import OffloadExecutor

TOOL_FIELDS = (
    "tool_calls",
    "offloaded",
    "fetch_calls",
    "raw_chars",
    "returned_chars",
    "fetch_chars",
)
SNAPSHOT_REPO = "tvoffload-snapshot"
PLATFORMS = {"x86_64": "linux/amd64", "arm64": "linux/arm64"}
FETCH_COMMAND = "tvoffload"
TEXT_COMMENT = (
    "Run as its own command: `tvoffload fetch <ref> <start_line> <num_lines>` to read lines, "
    "`tvoffload grep <ref> <pattern> [start]` to search them by Python regex, "
    "or `tvoffload excerpt <ref> <strategy> [max_lines] [max_chars]` for another excerpt "
    "(e.g. outline for code, errors for logs) or a larger budget"
)
JSON_COMMENT = (
    "Parts shown as <...> are omitted. Run as its own command: "
    "`tvoffload fetch_json <ref> <path> <start>` to read them, path is a JSON pointer such as "
    "/items/0 and start skips items, keys or chars; `tvoffload grep <ref> <pattern> [start]` "
    "to search keys and values by Python regex; or "
    "`tvoffload excerpt <ref> <strategy> [max_lines] [max_chars]` for another excerpt or a larger budget"
)
USAGE = (
    "Usage: `tvoffload fetch <ref> <start_line> <num_lines>`, "
    "`tvoffload fetch_json <ref> <path> <start>`, `tvoffload grep <ref> <pattern> [start]` "
    "or `tvoffload excerpt <ref> <strategy> [max_lines] [max_chars]`"
)
# Subcommand -> (min, max) number of arguments
COMMANDS = {"fetch": (3, 3), "fetch_json": (1, 3), "grep": (2, 3), "excerpt": (2, 4)}
# Appended to the task instructions in offload mode
OFFLOAD_INSTRUCTIONS = """
<offloaded_outputs>
Long command outputs are not truncated by the environment: they are offloaded, and you see a
`{"tvoffload": ...}` excerpt with a `ref` such as `out-1`. Do not re-run the command or re-read
the file in smaller pieces; read what you need from the ref instead, each as its own command:
- `tvoffload excerpt <ref> outline [max_lines] [max_chars]`: definitions with line numbers, for code
- `tvoffload excerpt <ref> errors [max_lines] [max_chars]`: failures and the final summary, for test or build logs
- `tvoffload excerpt <ref> head|tail|head_tail [max_lines] [max_chars]`: another excerpt or a larger budget
- `tvoffload grep <ref> <python_regex> [start]`: matching lines with their line numbers
- `tvoffload fetch <ref> <start_line> <num_lines>`: exact lines, numbered from 0 like line_start
- `tvoffload fetch_json <ref> <json_pointer> [start]`: part of a JSON output
</offloaded_outputs>
"""


class SweEnvironmentConfig(DockerEnvironmentConfig):
    image_arch: str = "x86_64"
    """x86_64 pulls the published images, arm64 uses images built locally by swebench"""
    tvcache_host: str = "127.0.0.1"
    tvcache_port: int = 7878
    network: str = "none"
    """Docker network of the containers, none keeps the agent from looking up upstream fixes"""


def arch_image(image: str, arch: str) -> str:
    """Map mini-SWE-agent's published x86_64 image name to the local arm64 build"""
    if arch == "x86_64":
        return image
    name = image.removeprefix("docker.io/").removeprefix("swebench/")
    return name.replace("sweb.eval.x86_64.", f"sweb.eval.{arch}.").replace("_1776_", "__")


def prepare(config: SweEnvironmentConfig) -> None:
    """Use the image and platform of image_arch, x86_64 images run emulated on arm64 hosts"""
    config.image = arch_image(config.image, config.image_arch)
    config.run_args = [
        *config.run_args,
        f"--platform={PLATFORMS[config.image_arch]}",
        f"--network={config.network}",
    ]


def docker_exec(config: SweEnvironmentConfig, container: str, command: str, cwd: str) -> dict:
    """Same as DockerEnvironment.execute, without the submission check"""
    cmd = [config.executable, "exec", "-w", cwd]
    for key in config.forward_env:
        if (value := os.getenv(key)) is not None:
            cmd.extend(["-e", f"{key}={value}"])
    for key, value in config.env.items():
        cmd.extend(["-e", f"{key}={value}"])
    cmd.extend([container, *config.interpreter, command])
    try:
        result = subprocess.run(
            cmd,
            text=True,
            timeout=config.timeout,
            encoding="utf-8",
            errors="replace",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        return {"output": result.stdout, "returncode": result.returncode, "exception_info": ""}
    except Exception as e:
        raw_output = getattr(e, "output", None)
        raw_output = (
            raw_output.decode("utf-8", errors="replace")
            if isinstance(raw_output, bytes)
            else (raw_output or "")
        )
        return {
            "output": raw_output,
            "returncode": -1,
            "exception_info": f"An error occurred while executing the command: {e}",
            "extra": {"exception_type": type(e).__name__, "exception": str(e)},
        }


async def docker(config: SweEnvironmentConfig, *args: str, timeout: int | None = None) -> str:
    result = await asyncio.to_thread(
        subprocess.run,
        [config.executable, *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=True,
    )
    return result.stdout.strip()


class BashCall(ToolCall):
    """Any bash command may change the container, so all of them are stateful"""

    def __init__(self, command: str, cwd: str):
        self.command = command
        self.cwd = cwd

    def to_dict(self) -> dict:
        return {"command": self.command, "cwd": self.cwd}


class DockerSandbox(Sandbox):
    """SWE-bench container as a sandbox, snapshots are committed images"""

    config: SweEnvironmentConfig

    async def start(self) -> None:
        image = self.env_id or self.config.image
        name = f"tvoffload-{uuid.uuid4().hex[:8]}"
        await docker(
            self.config,
            "run",
            "-d",
            "--name",
            name,
            "-w",
            self.config.cwd,
            *self.config.run_args,
            image,
            "sleep",
            self.config.container_timeout,
            timeout=self.config.pull_timeout,
        )
        self.env_id = name

    async def fork(self) -> DockerSandbox:
        snapshot = f"{SNAPSHOT_REPO}:{uuid.uuid4().hex}"
        await docker(self.config, "commit", self.env_id, snapshot)
        return type(self)(self.task_name, snapshot)

    async def execute(self, tool_call: BashCall) -> str:
        result = await asyncio.to_thread(
            docker_exec, self.config, self.env_id, tool_call.command, tool_call.cwd
        )
        return json.dumps(result)

    async def stop(self) -> None:
        if self.env_id is None:
            return
        action = "rmi" if self.env_id.startswith(f"{SNAPSHOT_REPO}:") else "rm"
        await asyncio.to_thread(
            subprocess.run,
            [self.config.executable, action, "-f", self.env_id],
            capture_output=True,
        )


class TrackedEnvironment(DockerEnvironment):
    """The stock docker environment that also counts tool calls and output sizes"""

    def __init__(self, **kwargs):
        self.stats = dict.fromkeys(TOOL_FIELDS, 0)
        super().__init__(config_class=SweEnvironmentConfig, **kwargs)

    def _start_container(self):
        prepare(self.config)
        super()._start_container()

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict:
        output = super().execute(action, cwd, timeout=timeout)
        self.count(output["output"], output["output"])
        return output

    def count(self, raw: str, observation: str) -> None:
        self.stats["tool_calls"] += 1
        self.stats["raw_chars"] += len(raw)
        self.stats["returned_chars"] += len(observation)

    def serialize(self) -> dict:
        return recursive_merge(super().serialize(), {"info": {"tool_stats": self.stats}})


class TvcacheEnvironment(TrackedEnvironment):
    """Commands go through TVCache, outputs are returned unchanged.

    The per-call timeout is ignored, sandboxes always use config.timeout.
    """

    def __init__(self, **kwargs):
        self.loop = asyncio.new_event_loop()
        self.executor: TvcacheToolExecutor | None = None
        self.history: list[BashCall] = []
        super().__init__(**kwargs)

    def _start_container(self):
        prepare(self.config)
        sandbox_class = type("SweSandbox", (DockerSandbox,), {"config": self.config})
        self.executor = TvcacheToolExecutor(
            sandbox_class,
            BashCall,
            f"swe-{self.config.image}",
            self.config.tvcache_host,
            self.config.tvcache_port,
        )
        self.loop.run_until_complete(self.executor.client.connect())

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict:
        self.history.append(BashCall(action.get("command", ""), cwd or self.config.cwd))
        raw, observation = self.loop.run_until_complete(self.run_tool())
        self._check_finished(raw)
        self.count(raw["output"], observation)
        return {**raw, "output": observation}

    async def run_tool(self) -> tuple[dict, str]:
        """Raw command result and the output the model sees"""
        raw = json.loads(await self.executor.lookup_or_execute(self.history))
        return raw, raw["output"]

    def cleanup(self):
        if getattr(self, "executor", None) is not None:
            self.loop.run_until_complete(self.executor.close())
            self.executor = None
            self.loop.close()


class OutputView:
    """Executor view that hands tvoffload only the output text of a command result"""

    def __init__(self, executor: TvcacheToolExecutor):
        self.executor = executor
        self.task_name = executor.task_name
        # tvoffload refetches through executor.client.find
        self.client = self
        self.last: dict = {}

    async def lookup_or_execute(self, history: list[BashCall]) -> str:
        self.last = json.loads(await self.executor.lookup_or_execute(history))
        return self.last["output"]

    async def find(self, task_id: str, path: list[str]) -> FoundOutput:
        return FoundOutput(await self.executor.client.find(task_id, path))


class FoundOutput:
    def __init__(self, found):
        self.found = found
        self.value = found.value and json.loads(found.value)["output"]

    async def __aenter__(self) -> FoundOutput:
        return self

    async def __aexit__(self, *exc) -> None:
        await self.found.release()


class OffloadEnvironment(TvcacheEnvironment):
    """TVCache plus tvoffload, the model fetches offloaded outputs with `tvoffload ...`"""

    def _start_container(self):
        super()._start_container()
        self.view = OutputView(self.executor)
        self.offload = OffloadExecutor(self.view, TEXT_COMMENT, JSON_COMMENT)

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict:
        command = action.get("command", "").strip()
        if command.split(" ", 1)[0] != FETCH_COMMAND:
            refs = len(self.offload.refs)
            # Counted after super().execute, which raises on the submission
            output = super().execute(action, cwd, timeout=timeout)
            self.stats["offloaded"] += len(self.offload.refs) - refs
            return output
        observation = self.loop.run_until_complete(self.fetch(command))
        self.stats["fetch_calls"] += 1
        self.stats["fetch_chars"] += len(observation)
        return {"output": observation, "returncode": 0, "exception_info": ""}

    async def run_tool(self) -> tuple[dict, str]:
        observation = await self.offload.run_tool(self.history)
        return self.view.last, observation

    async def fetch(self, command: str) -> str:
        try:
            name, *args = shlex.split(command)[1:]
        except ValueError:
            name, args = "", []
        low, high = COMMANDS.get(name, (1, 0))
        if not low <= len(args) <= high:
            return USAGE
        return await getattr(self.offload, name)(*args)
