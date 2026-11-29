import argparse
import json
from pathlib import Path

USAGE_FIELDS = (
    "calls",
    "prompt_tokens",
    "cached_tokens",
    "completion_tokens",
    "reasoning_tokens",
)


def summarize(traj: dict) -> dict:
    """Token usage and tool stats of one mini-SWE-agent trajectory"""
    usage = {**dict.fromkeys(USAGE_FIELDS, 0), "max_prompt_tokens": 0}
    for message in traj["messages"]:
        response = message.get("extra", {}).get("response")
        if not isinstance(response, dict):
            continue
        counts = response.get("usage") or {}
        prompt = counts.get("prompt_tokens") or 0
        usage["calls"] += 1
        usage["prompt_tokens"] += prompt
        usage["max_prompt_tokens"] = max(usage["max_prompt_tokens"], prompt)
        usage["cached_tokens"] += (counts.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        usage["completion_tokens"] += counts.get("completion_tokens") or 0
        usage["reasoning_tokens"] += (
            (counts.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
        )
    info = traj["info"]
    return {
        "instance_id": traj["instance_id"],
        "exit_status": info.get("exit_status", ""),
        "cost": info.get("model_stats", {}).get("instance_cost", 0.0),
        "usage": usage,
        "tools": info.get("tool_stats", {}),
    }


def ratio(a: float, b: float) -> float:
    return a / b if b else 0.0


def display(output: Path, report: Path | None) -> None:
    runs = [summarize(json.loads(p.read_text())) for p in sorted(output.glob("*/*.traj.json"))]
    print(f"== {output} ({len(runs)} trajectories)")
    if not runs:
        return
    n = len(runs)
    if report is not None:
        resolved = set(json.loads(report.read_text()).get("resolved_ids", []))
        count = sum(r["instance_id"] in resolved for r in runs)
        print(f"  resolved: {count}/{n} ({ratio(count, n):.1%})")
    submitted = sum(r["exit_status"] == "Submitted" for r in runs)
    print(f"  submitted: {submitted}/{n}")

    total = {field: sum(r["usage"][field] for r in runs) for field in USAGE_FIELDS}
    uncached = total["prompt_tokens"] - total["cached_tokens"]
    cost = sum(r["cost"] for r in runs)
    peaks = [r["usage"]["max_prompt_tokens"] for r in runs]
    print(
        f"  agent: calls={total['calls']}"
        f" prompt={total['prompt_tokens']} (cached={total['cached_tokens']} uncached={uncached})"
        f" completion={total['completion_tokens']} (reasoning={total['reasoning_tokens']})"
        f" cost=${cost:.4f}"
    )
    print(
        f"    avg per run: calls={total['calls'] / n:.1f}"
        f" prompt={total['prompt_tokens'] / n:.0f} uncached={uncached / n:.0f}"
        f" completion={total['completion_tokens'] / n:.0f} cost=${cost / n:.4f}"
    )
    print(f"    max prompt per call: avg over runs={sum(peaks) / n:.0f} max={max(peaks)}")

    stats = [r["tools"] for r in runs if r["tools"]]
    if not stats:
        return
    tools = {field: sum(s[field] for s in stats) for field in stats[0]}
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize mini-SWE-agent output dirs")
    parser.add_argument("outputs", nargs="+", type=Path)
    parser.add_argument(
        "--report",
        type=Path,
        nargs="*",
        default=[],
        help="swebench results.json of each output dir, in the same order",
    )
    args = parser.parse_args()
    for i, output in enumerate(args.outputs):
        display(output, args.report[i] if i < len(args.report) else None)


if __name__ == "__main__":
    main()
