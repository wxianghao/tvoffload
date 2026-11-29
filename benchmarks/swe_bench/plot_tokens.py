import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Reference palette: categorical slots 1-3 (they pass all-pairs CVD) and light surface tokens
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"


def load_steps(traj_path: Path) -> tuple[list[int], list[int], list[int]]:
    """Prompt and completion tokens of each model call, and calls that saw an offload"""
    prompts, completions, offloaded = [], [], []
    pending = False
    for message in json.loads(traj_path.read_text())["messages"]:
        response = message.get("extra", {}).get("response")
        if isinstance(response, dict):
            usage = response.get("usage") or {}
            prompts.append(usage.get("prompt_tokens") or 0)
            completions.append(usage.get("completion_tokens") or 0)
            if pending:
                offloaded.append(len(prompts))
                pending = False
        content = message.get("content")
        if message.get("role") == "tool" and isinstance(content, str) and '{"tvoffload"' in content:
            pending = True
    return prompts, completions, offloaded


def cumulative(values: list[int]) -> list[int]:
    total = 0
    out = []
    for value in values:
        total += value
        out.append(total)
    return out


def style(ax, title: str, ylabel: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", color=TEXT_PRIMARY, fontsize=12, pad=10)
    ax.set_xlabel("Model call", color=TEXT_SECONDARY)
    ax.set_ylabel(ylabel, color=TEXT_SECONDARY)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.tick_params(colors=TEXT_SECONDARY, length=0)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}k")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot cumulative tokens of one instance across runs")
    parser.add_argument("instance")
    parser.add_argument("outputs", nargs="+", type=Path, help="mini-SWE-agent output dirs")
    parser.add_argument("--labels", nargs="+", help="Series names, default the dir names")
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    labels = args.labels or [p.name for p in args.outputs]

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.8), facecolor=SURFACE)
    for color, label, output in zip(SERIES, labels, args.outputs):
        prompts, completions, offloaded = load_steps(output / args.instance / f"{args.instance}.traj.json")
        steps = list(range(1, len(prompts) + 1))
        totals = cumulative([p + c for p, c in zip(prompts, completions)])
        left.plot(steps, totals, color=color, linewidth=2, label=label)
        left.annotate(
            f"{label} {totals[-1] / 1000:.0f}k",
            (steps[-1], totals[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            color=TEXT_PRIMARY,
            fontsize=10,
        )
        right.plot(steps, prompts, color=color, linewidth=2, label=label)
        if offloaded:
            right.scatter(
                offloaded,
                [prompts[i - 1] for i in offloaded],
                s=64,
                facecolor=SURFACE,
                edgecolor=color,
                linewidth=2,
                zorder=3,
                label=f"{label}: call after an offload",
            )

    style(left, "Cumulative tokens (prompt + completion)", "Tokens")
    style(right, "Prompt tokens per call (context size)", "Tokens")
    left.legend(frameon=False, labelcolor=TEXT_SECONDARY, loc="upper left")
    right.legend(frameon=False, labelcolor=TEXT_SECONDARY, loc="lower right")
    fig.suptitle(args.instance, x=0.01, ha="left", color=TEXT_PRIMARY, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(args.output, dpi=160, facecolor=SURFACE)
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
