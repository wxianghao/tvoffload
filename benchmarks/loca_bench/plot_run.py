import argparse
import json
import re
import sys
from itertools import accumulate
from pathlib import Path

import matplotlib.pyplot as plt

# Shares the black and white paper style
import plot_compare  # noqa: F401
from matplotlib.ticker import AutoMinorLocator, MaxNLocator

# Prefix of the excerpt tvoffload.mcp returns in place of an offloaded output
EXCERPT_PREFIX = "tvoffload: this output"
FETCH_TOOL = "tvoffload_fetch"
# JSON whose keys LLMLingua dropped, as in {": "1",  for runs that predate the record
# of compressed tool calls; it misses compressed text that is not JSON
COMPRESSED_JSON = re.compile(r'(?:\{|\n)\s*":')
# Markers of the agent calls that issued a fetch, or a tool call whose output was compressed
MARKERS = {
    "offload": {"marker": "o", "color": "black", "label": "Fetch"},
    "compressed": {
        "marker": "s",
        "markerfacecolor": "white",
        "markeredgecolor": "black",
        "color": "black",
        "label": "Compression",
    },
}
LINES = {
    "baseline": {
        "color": "black",
        "linestyle": "--",
        "linewidth": 1.6,
        "label": "Baseline",
    },
    "offload": {
        "color": "black",
        "linestyle": "-",
        "linewidth": 1.8,
        "label": "Offload",
    },
    "compressed": {
        "color": "0.45",
        "linestyle": "-.",
        "linewidth": 1.6,
        "label": "Compressed",
    },
}


def load_run(state: Path) -> dict:
    """Cost and prompt tokens of each agent call, the first call whose prompt holds an
    excerpt, and the calls that issued a fetch or a tool call whose output was offloaded
    or compressed"""
    stats = json.loads((state / "tvoffload_stats.json").read_text())
    messages = json.loads((state / "trajectory.json").read_text())["conversation"][
        "full_messages_history"
    ]
    recorded = stats["tools"].get("compressed_tool_calls")
    calls = 0
    tool_calls = 0
    issuer = {}  # tool call id -> agent call that issued it
    excerpts, fetches, compressed = set(), set(), set()
    for message in messages:
        if message["role"] == "assistant":
            calls += 1
            for tool_call in message.get("tool_calls") or []:
                tool_calls += 1
                issuer[tool_call["id"]] = calls
                if tool_call["function"]["name"] == FETCH_TOOL:
                    fetches.add(calls)
                if recorded and tool_calls in recorded:
                    compressed.add(calls)
        elif message["role"] == "tool":
            content = message["content"]
            if content.startswith(EXCERPT_PREFIX):
                excerpts.add(issuer.get(message.get("tool_call_id"), calls))
            if recorded is None and len(COMPRESSED_JSON.findall(content)) >= 5:
                compressed.add(issuer.get(message.get("tool_call_id"), calls))
    if recorded is None and stats["mode"] == "compressed":
        print(
            f"{state}: no record of compressed tool calls, found {len(compressed)} of "
            f"{stats['tools']['compressed']} by their dropped JSON keys",
            file=sys.stderr,
        )
    per_call = stats["usage"]["per_call"]
    return {
        "costs": [c["cost"] for c in per_call],
        "prompts": [c["prompt_tokens"] for c in per_call],
        # The next call after the first offload reads the excerpt
        "first_offload": min(excerpts) + 1 if excerpts else None,
        "excerpts": sorted(excerpts),
        "offload": sorted(fetches),
        "compressed": sorted(compressed),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Cumulative cost per agent call of one run of each mode"
    )
    parser.add_argument("baseline", type=Path, help="state dir of the baseline run")
    parser.add_argument("offload", type=Path, help="state dir of the offload run")
    parser.add_argument("--compressed", type=Path, help="state dir of a compressed run")
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()

    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ends = {}
    first_offload = None
    states = {"baseline": args.baseline, "offload": args.offload}
    if args.compressed:
        states["compressed"] = args.compressed
    for mode, state in states.items():
        run = load_run(state)
        total = list(accumulate(run["costs"]))
        ax.plot(range(1, len(total) + 1), total, **LINES[mode])
        ends[mode] = (len(total), total[-1])
        if mode == "offload":
            first_offload = run["first_offload"]
        if marked := [x for x in run.get(mode, []) if x <= len(total)]:
            ax.plot(
                marked,
                [total[x - 1] for x in marked],
                linestyle="none",
                markersize=5,
                zorder=4,
                **MARKERS[mode],
            )
            print(f"{mode}: {MARKERS[mode]['label'].lower()} at calls {marked}")
    # Final costs at the line ends
    for mode, (x, y) in ends.items():
        ax.annotate(
            f"${y:.3f}",
            (x, y),
            xytext=(4, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=10,
        )
    for mode, (calls, cost) in ends.items():
        change = cost / ends["baseline"][1] - 1
        print(f"{mode}: ${cost:.4f} in {calls} calls ({change:+.1%} vs baseline)")
    print(f"first offload at call {first_offload}")

    ax.set_xlabel("Agent call")
    ax.set_ylabel("Cumulative cost (USD)")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    last = max(x for x, _ in ends.values())
    ax.set_xlim(0, last * 1.18)
    ax.set_ylim(0, max(y for _, y in ends.values()) * 1.12)
    ax.legend(loc="upper left", handlelength=2.4, fontsize=10)
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(args.output.with_suffix(".png"), bbox_inches="tight")
    print(f"saved {args.output.with_suffix('.pdf')} and .png")


if __name__ == "__main__":
    main()
