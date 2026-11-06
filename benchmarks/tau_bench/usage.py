import threading

import tau_bench.agents.chat_react_agent
import tau_bench.agents.few_shot_agent
import tau_bench.agents.tool_calling_agent
import tau_bench.envs.user
from tau_bench.types import EnvRunResult

FIELDS = (
    "calls",
    "prompt_tokens",
    "cached_tokens",
    "completion_tokens",
    "reasoning_tokens",
    "cost",
)
ROLES = {
    tau_bench.agents.chat_react_agent: "agent",
    tau_bench.agents.few_shot_agent: "agent",
    tau_bench.agents.tool_calling_agent: "agent",
    tau_bench.envs.user: "user",
}

# A task runs get_env and agent.solve in one worker thread
local = threading.local()


def reset() -> None:
    local.usage = {role: dict.fromkeys(FIELDS, 0) for role in ("agent", "user")}


def current() -> dict:
    if not hasattr(local, "usage"):
        reset()
    return local.usage


def record(role: str, res) -> None:
    counts = current()[role]
    usage = res.usage
    prompt_details = usage.prompt_tokens_details
    completion_details = usage.completion_tokens_details
    counts["calls"] += 1
    counts["prompt_tokens"] += usage.prompt_tokens or 0
    counts["cached_tokens"] += (prompt_details and prompt_details.cached_tokens) or 0
    counts["completion_tokens"] += usage.completion_tokens or 0
    counts["reasoning_tokens"] += (
        completion_details and completion_details.reasoning_tokens
    ) or 0
    counts["cost"] += res._hidden_params.get("response_cost") or 0


def counted(completion, role: str):
    def wrapper(*args, **kwargs):
        res = completion(*args, **kwargs)
        record(role, res)
        return res

    return wrapper


def install() -> None:
    """Count every litellm completion made by tau-bench agents and users"""
    for module, role in ROLES.items():
        module.completion = counted(module.completion, role)


def tracked_agent(agent):
    """Attach the usage of each task to its result info"""
    solve = agent.solve

    def wrapper(*args, **kwargs):
        res = solve(*args, **kwargs)
        res.info["usage"] = current()
        return res

    agent.solve = wrapper
    return agent


def display_usage(results: list[EnvRunResult]) -> None:
    runs = [r.info["usage"] for r in results if "usage" in r.info]
    print(f"📊 Token usage ({len(runs)} of {len(results)} runs recorded)")
    if not runs:
        return
    for role in ("agent", "user"):
        total = {field: sum(run[role][field] for run in runs) for field in FIELDS}
        print(
            f"  {role}: calls={total['calls']}"
            f" prompt={total['prompt_tokens']} (cached={total['cached_tokens']})"
            f" completion={total['completion_tokens']} (reasoning={total['reasoning_tokens']})"
            f" cost=${total['cost']:.4f}"
        )
        print(
            f"    avg per run: prompt={total['prompt_tokens'] / len(runs):.0f}"
            f" completion={total['completion_tokens'] / len(runs):.0f}"
            f" cost=${total['cost'] / len(runs):.4f}"
        )
