import argparse
import json
from collections import defaultdict
from pathlib import Path

TOOL_FIELDS = (
    "tool_calls",
    "offloaded",
    "fetch_calls",
    "raw_chars",
    "returned_chars",
    "fetch_chars",
    # The compressed mode's outputs compressed by LLMLingua-2 and the time it took
    "compressed",
    "compress_seconds",
)
USAGE_FIELDS = (
    "calls",
    "prompt_tokens",
    "cached_tokens",
    "completion_tokens",
    "reasoning_tokens",
    "cost",
)
# Written by run.py into each task's state directory next to LOCA's eval.json
STATS_FILE = "tvoffload_stats.json"


def summarize(state: Path) -> dict:
    """LOCA's eval result and the tvoffload stats of one task state"""
    evaluation = state / "eval.json"
    stats = state / STATS_FILE
    return {
        "task": state.parent.name,
        "eval": json.loads(evaluation.read_text()) if evaluation.exists() else {},
        "stats": json.loads(stats.read_text()) if stats.exists() else {},
    }


def ratio(a: float, b: float) -> float:
    return a / b if b else 0.0


def display(output: Path) -> None:
    states = sorted(output.glob("tasks/*/state*"))
    runs = [summarize(state) for state in states if (state / STATS_FILE).exists()]
    print(f"== {output} ({len(runs)} runs)")
    if not runs:
        return
    # Runs before the sandbox have no "sandbox", their agents could reach the mock databases
    sandboxed = sum(bool(r["stats"].get("sandbox")) for r in runs)
    if 0 < sandboxed < len(runs):
        print(
            f"  WARNING: {sandboxed} runs with the code sandbox and "
            f"{len(runs) - sandboxed} without are summarized together"
        )
    n = len(runs)
    accuracy = [r["eval"].get("accuracy") or 0.0 for r in runs]
    errors = sum(r["eval"].get("status") != "success" for r in runs)
    print(f"  accuracy: {sum(accuracy) / n:.3f} (errors={errors})")
    per_task = defaultdict(list)
    for r, acc in zip(runs, accuracy):
        per_task[r["task"]].append(acc)
    for task, values in sorted(per_task.items()):
        print(f"    {task}: {sum(values) / len(values):.2f} over {len(values)}")

    usage = [r["stats"]["usage"] for r in runs]
    total = {field: sum(u[field] for u in usage) for field in USAGE_FIELDS}
    uncached = total["prompt_tokens"] - total["cached_tokens"]
    peaks = [u["max_prompt_tokens"] for u in usage]
    print(
        f"  agent: calls={total['calls']}"
        f" prompt={total['prompt_tokens']} (cached={total['cached_tokens']} uncached={uncached})"
        f" completion={total['completion_tokens']} (reasoning={total['reasoning_tokens']})"
        f" cost=${total['cost']:.4f}"
    )
    print(
        f"    avg per run: calls={total['calls'] / n:.1f}"
        f" prompt={total['prompt_tokens'] / n:.0f} uncached={uncached / n:.0f}"
        f" completion={total['completion_tokens'] / n:.0f} cost=${total['cost'] / n:.4f}"
    )
    print(
        f"    max prompt per call: avg over runs={sum(peaks) / n:.0f} max={max(peaks)}"
    )

    stats = [r["stats"]["tools"] for r in runs]
    # Runs before a field existed count it as 0
    tools = {field: sum(s.get(field, 0) for s in stats) for field in TOOL_FIELDS}
    raw = tools["raw_chars"]
    print(
        f"  tools: calls={tools['tool_calls']}"
        f" offloaded={tools['offloaded']} ({ratio(tools['offloaded'], tools['tool_calls']):.0%})"
        f" fetch_calls={tools['fetch_calls']}"
        f" ({ratio(tools['fetch_calls'], tools['offloaded']):.2f} per offload)"
        f" compressed={tools['compressed']} ({tools['compress_seconds']:.1f}s)"
    )
    print(
        f"    chars: raw={raw} returned={tools['returned_chars']} fetched={tools['fetch_chars']}"
        f" compression={ratio(tools['returned_chars'], raw):.2f}"
        f" with fetch={ratio(tools['returned_chars'] + tools['fetch_chars'], raw):.2f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize LOCA-bench output dirs of run.py"
    )
    parser.add_argument("outputs", nargs="+", type=Path)
    for output in parser.parse_args().outputs:
        display(output)


if __name__ == "__main__":
    main()
