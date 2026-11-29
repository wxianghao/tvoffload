import argparse
import sys
import tempfile

import minisweagent.environments
import yaml
from minisweagent.config import get_config_from_spec
from minisweagent.run.benchmarks import swebench

from swe_env import OFFLOAD_INSTRUCTIONS

MODES = {
    "baseline": "swe_env.TrackedEnvironment",
    "tvcache": "swe_env.TvcacheEnvironment",
    "offload": "swe_env.OffloadEnvironment",
}


def main() -> None:
    """mini-SWE-agent's SWE-bench runner with --mode, other flags go to mini as is"""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--mode", choices=MODES, default="offload")
    args, rest = parser.parse_known_args()
    # mini only passes the instance image to environment_class "docker"
    minisweagent.environments._ENVIRONMENT_MAPPING["docker"] = MODES[args.mode]
    if args.mode == "offload":
        rest += ["-c", offload_config()]
    sys.argv = [sys.argv[0], *rest]
    swebench.app()


def offload_config() -> str:
    """Config file adding OFFLOAD_INSTRUCTIONS to mini's SWE-bench task template, applied last"""
    template = get_config_from_spec("swebench")["agent"]["instance_template"]
    config = {"agent": {"instance_template": template + OFFLOAD_INSTRUCTIONS}}
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        yaml.safe_dump(config, f)
    return f.name


if __name__ == "__main__":
    main()
