import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, MaxNLocator

# Shares the black and white paper style, the lines of the modes and the loader
from plot_run import LINES, MARKERS, load_run

# Calls whose prompt LOCA trimmed to fit the context window, all modes
# White, over the other markers, so one at the same point stays visible
TRIM_MARKER = {
    "marker": "X",
    "markerfacecolor": "white",
    "markeredgecolor": "black",
    "color": "black",
    "label": "Context trimmed",
    "zorder": 6,
}


def trimmed_calls(state: Path) -> list[int]:
    """Calls (steps) whose prompt LOCA trimmed, from the events of the trajectory"""
    events = json.loads((state / "trajectory.json").read_text()).get("events", {})
    return sorted(e["step"] for e in events.get("trim", []))


def mark(ax, calls: list[int], prompts: list[int], style: dict, **kwargs) -> None:
    if calls := [x for x in calls if x <= len(prompts)]:
        ax.plot(
            calls,
            [prompts[x - 1] / 1e3 for x in calls],
            linestyle="none",
            **{"markersize": 5.5, "zorder": 4, **style, **kwargs},
        )
        if style["label"]:
            print(f"  {style['label'].lower()} at calls {calls}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prompt tokens of each agent call of one run of each mode"
    )
    parser.add_argument("baseline", type=Path, help="state dir of the baseline run")
    parser.add_argument("offload", type=Path, help="state dir of the offload run")
    parser.add_argument("--compressed", type=Path, help="state dir of a compressed run")
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()

    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    states = {"baseline": args.baseline, "offload": args.offload}
    if args.compressed:
        states["compressed"] = args.compressed
    ends = {}
    trims = []
    for mode, state in states.items():
        run = load_run(state)
        prompts = run["prompts"]
        ax.plot(
            range(1, len(prompts) + 1), [p / 1e3 for p in prompts], **LINES[mode]
        )
        ends[mode] = (len(prompts), prompts[-1])
        print(f"{mode}: {len(prompts)} calls, last {prompts[-1]}, max {max(prompts)}")
        if mode in MARKERS:
            mark(ax, run[mode], prompts, MARKERS[mode])
        trims += [(x, prompts) for x in trimmed_calls(state)]
        print(f"  context trimmed at calls {trimmed_calls(state)}")
    # One legend entry for the trims of all modes
    for i, (x, prompts) in enumerate(trims):
        style = TRIM_MARKER if i == 0 else {**TRIM_MARKER, "label": None}
        mark(ax, [x], prompts, style, markersize=8)
    # Last prompt size at the line ends
    for mode, (x, y) in ends.items():
        ax.annotate(
            f"{y / 1e3:.1f}K",
            (x, y / 1e3),
            # Below the line end, clear of a longer line passing above it
            xytext=(4, -9 if mode == "compressed" else 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=10,
        )

    ax.set_xlabel("Agent call")
    ax.set_ylabel("Prompt tokens (thousands)")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.set_xlim(0, max(x for x, _ in ends.values()) * 1.15)
    ax.set_ylim(0, max(y for _, y in ends.values()) / 1e3 * 1.15)
    ax.legend(loc="lower right", ncols=2, handlelength=2.4, fontsize=10)
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(args.output.with_suffix(".png"), bbox_inches="tight")
    print(f"saved {args.output.with_suffix('.pdf')} and .png")


if __name__ == "__main__":
    main()
