import argparse

import tau_bench.run
from tau_bench.envs import get_env
from tau_bench.types import RunConfig

import usage
from adapter import OffloadEnv, TrackedEnv


def parse_args() -> argparse.Namespace:
    """Flags follow RunConfig fields, e.g. model_provider -> --model-provider"""
    parser = argparse.ArgumentParser()
    for name, field in RunConfig.model_fields.items():
        flag = "--" + name.replace("_", "-")
        if name == "task_ids":
            parser.add_argument(flag, type=int, nargs="+")
        elif field.annotation in (int, float):
            parser.add_argument(flag, type=field.annotation)
        else:
            parser.add_argument(flag, required=field.is_required())
    parser.add_argument("--mode", choices=["offload", "baseline"], default="offload")
    parser.add_argument("--tvcache-host", default="127.0.0.1")
    parser.add_argument("--tvcache-port", type=int, default=7878)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = RunConfig(
        **{
            name: value
            for name, value in vars(args).items()
            if name in RunConfig.model_fields and value is not None
        }
    )
    envs: list[OffloadEnv] = []

    def tracked_get_env(env_name: str, **kwargs):
        usage.reset()
        env = get_env(env_name, **kwargs)
        # Baseline is the original tau-bench env, no tvcache or tvoffload
        if args.mode == "baseline":
            return TrackedEnv(env)
        env = OffloadEnv(
            env,
            f"{env_name}-{kwargs['task_split']}",
            args.tvcache_host,
            args.tvcache_port,
        )
        envs.append(env)
        return env

    agent_factory = tau_bench.run.agent_factory
    usage.install()
    # tau_bench.run.run builds every env and the agent through these
    tau_bench.run.get_env = tracked_get_env
    tau_bench.run.agent_factory = lambda **kwargs: usage.tracked_agent(
        agent_factory(**kwargs)
    )
    try:
        results = tau_bench.run.run(config)
    finally:
        for env in envs:
            env.close()
    usage.display_usage(results)


if __name__ == "__main__":
    main()
