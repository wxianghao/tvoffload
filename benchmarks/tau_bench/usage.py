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
    local.usage = {
        role: {**dict.fromkeys(FIELDS, 0), "max_prompt_tokens": 0, "per_call": []}
        for role in ("agent", "user")
    }


def current() -> dict:
    if not hasattr(local, "usage"):
        reset()
    return local.usage


def record(role: str, res) -> None:
    counts = current()[role]
    usage = res.usage
    prompt_details = usage.prompt_tokens_details
    completion_details = usage.completion_tokens_details
    call = {
        "prompt_tokens": usage.prompt_tokens or 0,
        "cached_tokens": (prompt_details and prompt_details.cached_tokens) or 0,
        "completion_tokens": usage.completion_tokens or 0,
        "reasoning_tokens": (completion_details and completion_details.reasoning_tokens) or 0,
        "cost": res._hidden_params.get("response_cost") or 0,
    }
    counts["calls"] += 1
    for field, value in call.items():
        counts[field] += value
    counts["max_prompt_tokens"] = max(counts["max_prompt_tokens"], call["prompt_tokens"])
    # Each call in order, for per-step curves
    counts["per_call"].append(call)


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
    """Attach the token usage and tool stats of each task to its result info"""
    solve = agent.solve

    def wrapper(env, *args, **kwargs):
        res = solve(env, *args, **kwargs)
        res.info["usage"] = current()
        res.info["tools"] = dict(env.stats)
        return res

    agent.solve = wrapper
    return agent


def ratio(a: float, b: float) -> float:
    return a / b if b else 0.0


def display_usage(results: list[EnvRunResult]) -> None:
    runs = [r.info for r in results if "usage" in r.info]
    print(f"📊 Usage ({len(runs)} of {len(results)} runs recorded)")
    if not runs:
        return
    n = len(runs)
    for role in ("agent", "user"):
        total = {field: sum(run["usage"][role][field] for run in runs) for field in FIELDS}
        uncached = total["prompt_tokens"] - total["cached_tokens"]
        peaks = [run["usage"][role]["max_prompt_tokens"] for run in runs]
        print(
            f"  {role}: calls={total['calls']}"
            f" prompt={total['prompt_tokens']} (cached={total['cached_tokens']} uncached={uncached})"
            f" completion={total['completion_tokens']} (reasoning={total['reasoning_tokens']})"
            f" cost=${total['cost']:.4f}"
        )
        print(
            f"    avg per run: calls={total['calls'] / n:.1f}"
            f" prompt={total['prompt_tokens'] / n:.0f} uncached={uncached / n:.0f}"
            f" completion={total['completion_tokens'] / n:.0f} cost=${total['cost'] / n:.4f}"
        )
        print(f"    max prompt per call: avg over runs={sum(peaks) / n:.0f} max={max(peaks)}")

    tools = {field: sum(run["tools"][field] for run in runs) for field in runs[0]["tools"]}
    raw = tools["raw_chars"]
    print(
        f"  tools: calls={tools['tool_calls']}"
        f" offloaded={tools['offloaded']} ({ratio(tools['offloaded'], tools['tool_calls']):.0%})"
        f" fetch_calls={tools['fetch_calls']}"
        f" ({ratio(tools['fetch_calls'], tools['offloaded']):.2f} per offload)"
    )
    print(
        f"    chars: raw={raw} returned={tools['returned_chars']} fetched={tools['fetch_chars']}"
        f" compression={ratio(tools['returned_chars'], raw):.2f}"
        f" with fetch={ratio(tools['returned_chars'] + tools['fetch_chars'], raw):.2f}"
    )
