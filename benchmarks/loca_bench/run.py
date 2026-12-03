import argparse
import functools
import json
import os
import socket
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
# The clone made by setup.sh, its modules import as top-level packages (gem, inference, loca)
LOCA_ROOT = Path(os.getenv("LOCA_BENCH_ROOT", HERE / "LOCA-bench")).resolve()
sys.path.insert(0, str(LOCA_ROOT))

import loca_env
import metrics
from inference import run_react
from loca.cli.main import app


def main() -> None:
    """LOCA-bench's `loca run` with --mode, other flags go to loca run as is"""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--mode", choices=loca_env.MODES, default="offload")
    parser.add_argument("--tvcache-host", default="127.0.0.1")
    parser.add_argument("--tvcache-port", type=int, default=7878)
    parser.add_argument(
        "--cost-model",
        help="litellm model name to price calls, default the --model of loca run",
    )
    parser.add_argument(
        "--tasks", nargs="+", help="Only these tasks, e.g. CanvasListTestS2LEnv"
    )
    parser.add_argument(
        "--states",
        type=int,
        nargs="+",
        help="Only these states (seeds) of each task, from 0",
    )
    parser.add_argument("-c", "--config-file", required=True)
    parser.add_argument("-o", "--output-dir")
    args, rest = parser.parse_known_args()
    if not LOCA_ROOT.is_dir():
        sys.exit(
            f"LOCA-bench not found at {LOCA_ROOT}, run benchmarks/loca_bench/setup.sh"
        )
    if args.mode != "baseline":
        check_tvcache(args.tvcache_host, args.tvcache_port)
    output = Path(args.output_dir or HERE / "results" / args.mode).resolve()
    check_sandbox(output)
    states = state_numbers(Path(args.config_file))
    config = select_configs(Path(args.config_file), states, args.tasks, args.states)
    # Picklable, so LOCA's worker processes run each task through loca_env.run_task
    run_react.run_single_task = functools.partial(
        loca_env.run_task,
        args.mode,
        args.tvcache_host,
        args.tvcache_port,
        args.cost_model,
        states,
    )
    app(
        ["run", "-c", config, "-o", str(output), *rest],
        prog_name="loca",
        standalone_mode=False,
    )
    metrics.display(output)


def check_tvcache(host: str, port: int) -> None:
    """Exit unless the TVCache server of the tvcache and offload modes is up.

    Each task would fail on its own otherwise, after LOCA cleared its state dir.
    """
    try:
        socket.create_connection((host, port), timeout=3).close()
    except OSError as e:
        sys.exit(
            f"TVCache server not reachable at {host}:{port} ({e}), start it first, "
            "e.g. target/debug/tvcache of tvcache-rust"
        )


def check_sandbox(output: Path) -> None:
    """Exit unless the sandbox image runs, writes to output, where task workspaces go,
    and sees the python_execute script of the LOCA-bench clone.

    Docker mounts an empty directory for a host path it does not share; colima, for
    one, shares only $HOME by default.
    """
    output.mkdir(parents=True, exist_ok=True)
    probe = output / ".sandbox-check"
    probe.unlink(missing_ok=True)
    script = LOCA_ROOT / "gem/tools/mcp_server/python_execute/server.py"
    run = ["docker", "run", "--rm", f"--volume={output}:{output}"]
    run += [f"--volume={script}:{loca_env.SANDBOX_SCRIPT}:ro"]
    run += [f"--user={os.getuid()}:{os.getgid()}", loca_env.SANDBOX_IMAGE]
    run += ["sh", "-c", f"touch {probe} && test -f {loca_env.SANDBOX_SCRIPT}"]
    result = subprocess.run(run, capture_output=True, text=True, check=False)
    if result.returncode or not probe.exists():
        sys.exit(
            f"The sandbox cannot write to {output} or read {script}: "
            f"{result.stderr.strip()}\n"
            "Run benchmarks/loca_bench/setup.sh to build the image, start Docker, and "
            "keep both paths in a directory Docker shares with the containers"
        )
    probe.unlink()


def state_numbers(path: Path) -> dict[tuple[str, int], int]:
    """(task, seed) -> state, a task's states are its configs in file order"""
    seen = defaultdict(int)
    numbers = {}
    for config in json.loads(path.read_text())["configurations"]:
        numbers[(config["name"], config["env_params"].get("seed"))] = seen[
            config["name"]
        ]
        seen[config["name"]] += 1
    return numbers


def select_configs(
    path: Path,
    numbers: dict[tuple[str, int], int],
    tasks: list[str] | None,
    states: list[int] | None,
) -> str:
    """Config file with only the given tasks and states, the original one if both are None"""
    if tasks is None and states is None:
        return str(path)
    selected = []
    for config in json.loads(path.read_text())["configurations"]:
        state = numbers[(config["name"], config["env_params"].get("seed"))]
        if (tasks is None or config["name"] in tasks) and (
            states is None or state in states
        ):
            selected.append(config)
    if not selected:
        sys.exit(f"No configs in {path} match --tasks and --states")
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump({"configurations": selected}, f, indent=2)
    return f.name


if __name__ == "__main__":
    main()
