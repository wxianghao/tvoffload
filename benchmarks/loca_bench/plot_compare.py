import argparse
import json
import math
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator

# Black and white paper style: serif text, black box, inward ticks on all sides, no grid
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 12,
        "axes.labelsize": 13,
        "axes.linewidth": 1.0,
        "legend.fontsize": 11,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 4,
        "ytick.major.size": 4,
        "ytick.minor.size": 2,
        "xtick.minor.visible": False,
        "legend.frameon": False,
        "savefig.dpi": 300,
    }
)
# White with hatching, solid dark gray and dotted light gray stay apart in print
STYLES = {
    "baseline": {
        "facecolor": "white",
        "edgecolor": "black",
        "hatch": "///",
        "label": "Baseline",
    },
    "offload": {
        "facecolor": "0.45",
        "edgecolor": "black",
        "hatch": "",
        "label": "Offload",
    },
    "compressed": {
        "facecolor": "0.85",
        "edgecolor": "black",
        "hatch": "...",
        "label": "Compressed",
    },
}
MODES = tuple(STYLES)
ERROR_STYLE = {"ecolor": "black", "elinewidth": 1.0, "capsize": 2.5, "capthick": 1.0}
# Width of the bars of a group, shared by its modes
GROUP_WIDTH = 0.8


def load_rounds(results: Path, mode: str, task: str) -> dict[int, list[dict]]:
    """Runs of task by round, from the complete output dirs <mode> (round 1) and <mode>-r<N>"""
    rounds = {}
    for run_dir in sorted(results.glob(f"{mode}*")):
        suffix = run_dir.name.removeprefix(mode)
        if suffix and not (suffix.startswith("-r") and suffix[2:].isdigit()):
            continue
        states = sorted((run_dir / "tasks" / task).glob("state*"))
        # Skip unfinished rounds, where some states have no evaluation yet
        if not states or not all((s / "eval.json").exists() for s in states):
            continue
        runs = []
        for state in states:
            stats = json.loads((state / "tvoffload_stats.json").read_text())
            evaluation = json.loads((state / "eval.json").read_text())
            usage = stats["usage"]
            runs.append(
                {
                    "state": int(state.name.removeprefix("state")),
                    "correct": evaluation["accuracy"] == 1.0,
                    "cost": usage["cost"],
                    "cached": usage["cached_tokens"],
                    "uncached": usage["prompt_tokens"] - usage["cached_tokens"],
                    "reasoning": usage["reasoning_tokens"],
                    "answer": usage["completion_tokens"] - usage["reasoning_tokens"],
                }
            )
        rounds[int(suffix[2:]) if suffix else 1] = runs
    return rounds


def mean_sem(values: list[float]) -> tuple[float, float]:
    if not values:
        return math.nan, 0.0
    if len(values) == 1:
        return values[0], 0.0
    return statistics.mean(values), statistics.stdev(values) / math.sqrt(len(values))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """Proportion with its 95% Wilson interval"""
    p = k / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return p, center - half, center + half


def groups(runs: list[dict]) -> list[tuple[str, list[dict]]]:
    """Runs of each state, then all of them"""
    states = sorted({r["state"] for r in runs})
    return [(f"State {s}", [r for r in runs if r["state"] == s]) for s in states] + [
        ("All", runs)
    ]


def offsets(modes) -> list[tuple[str, float, float]]:
    """(mode, offset, width) of each mode's bar in a group"""
    width = GROUP_WIDTH / len(modes)
    return [(m, (i - (len(modes) - 1) / 2) * width, width) for i, m in enumerate(modes)]


def bars(ax, x, heights, errors, mode: str, offset: float, width: float) -> None:
    ax.bar(
        [i + offset for i in x],
        heights,
        width,
        yerr=errors,
        error_kw=ERROR_STYLE,
        linewidth=1.0,
        **{k: v for k, v in STYLES[mode].items()},
    )


def finish(ax, labels: list[str], ylabel: str) -> None:
    ax.set_xticks(range(len(labels)), labels)
    ax.set_xlim(-0.6, len(labels) - 0.4)
    ax.set_ylabel(ylabel)
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    # The "All" group is set apart from the per-state groups
    ax.axvline(len(labels) - 1.5, color="black", linewidth=0.6, linestyle=":")
    ax.legend(loc="upper left", ncols=3, handlelength=1.6, handleheight=1.0)


def plot_cost(runs: dict[str, list[dict]], output: Path) -> None:
    """Mean cost of the correct runs of each state, mean ± standard error"""
    labels = [label for label, _ in groups(runs["baseline"])]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    top = 0.0
    for mode, offset, width in offsets(runs):
        stats = [
            mean_sem([r["cost"] for r in group if r["correct"]])
            for _, group in groups(runs[mode])
        ]
        means = [m for m, _ in stats]
        errors = [e for _, e in stats]
        bars(ax, range(len(labels)), means, errors, mode, offset, width)
        for i, (_, group) in enumerate(groups(runs[mode])):
            n = sum(r["correct"] for r in group)
            height = means[i] + errors[i]
            ax.text(i + offset, height, f"{n}", ha="center", va="bottom", fontsize=7)
            top = max(top, height)
    ax.set_ylim(0, top * 1.35)
    finish(ax, labels, "Cost per correct run (USD)")
    fig.tight_layout()
    save(fig, output)


def plot_accuracy(runs: dict[str, list[dict]], output: Path) -> None:
    """Accuracy of each state with 95% Wilson intervals"""
    labels = [label for label, _ in groups(runs["baseline"])]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for mode, offset, width in offsets(runs):
        intervals = [
            wilson(sum(r["correct"] for r in group), len(group))
            for _, group in groups(runs[mode])
        ]
        values = [100 * p for p, _, _ in intervals]
        errors = [
            [100 * (p - lo) for p, lo, _ in intervals],
            [100 * (hi - p) for p, _, hi in intervals],
        ]
        bars(ax, range(len(labels)), values, errors, mode, offset, width)
    ax.set_ylim(0, 118)
    ax.set_yticks(range(0, 101, 20))
    finish(ax, labels, "Accuracy (%)")
    fig.tight_layout()
    save(fig, output)


# Token kinds of the breakdown, each panel's segments from left to right
TOKEN_PANELS = (
    (
        "Input tokens",
        (
            ("cached", "Cached", {"facecolor": "0.82", "hatch": ""}),
            ("uncached", "Uncached", {"facecolor": "white", "hatch": "///"}),
        ),
    ),
    (
        "Output tokens",
        (
            ("answer", "Answer", {"facecolor": "0.45", "hatch": ""}),
            ("reasoning", "Reasoning", {"facecolor": "white", "hatch": "xxx"}),
        ),
    ),
)


def plot_tokens(runs: dict[str, list[dict]], output: Path) -> None:
    """Tokens of all correct runs by kind, as horizontal stacked bars.

    Input and output tokens differ by two orders of magnitude, so each gets its own
    panel and scale.
    """
    modes = tuple(reversed(list(runs)))  # bottom to top, so the first mode is on top
    correct = {m: [r for r in runs[m] if r["correct"]] for m in modes}
    labels = [STYLES[m]["label"] for m in modes]
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 1.2 + 0.75 * len(modes)), sharey=True)
    for ax, (title, kinds), digits in zip(axes, TOKEN_PANELS, (1, 2)):
        totals = {
            m: sum(r[k] for r in correct[m] for k, _, _ in kinds) / 1e6 for m in modes
        }
        for y, mode in enumerate(modes):
            left = 0.0
            for key, name, style in kinds:
                value = sum(r[key] for r in correct[mode]) / 1e6
                ax.barh(
                    y,
                    value,
                    0.5,
                    left=left,
                    edgecolor="black",
                    linewidth=1.0,
                    label=name if y == 0 else None,
                    **style,
                )
                left += value
            ax.text(
                left, y, f"  {left:.{digits}f}M", ha="left", va="center", fontsize=10
            )
        ax.set_xlim(0, max(totals.values()) * 1.32)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("Tokens (millions)")
        ax.xaxis.set_minor_locator(AutoMinorLocator())
        ax.tick_params(axis="y", which="both", left=False, right=False)
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.3),
            ncols=2,
            handlelength=1.6,
            handleheight=1.0,
        )
    axes[0].set_yticks(range(len(modes)), labels, fontsize=11)
    axes[0].set_ylim(-0.5, len(modes) - 0.2)
    fig.tight_layout()
    save(fig, output)


def save(fig, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), bbox_inches="tight")
    plt.close(fig)
    print(f"saved {output.with_suffix('.pdf')} and .png")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Cost, accuracy and tokens per state of a LOCA task, by mode"
    )
    parser.add_argument(
        "results",
        type=Path,
        help="dir with <prefix>-<mode>* dirs, e.g. 128k-offload-r2",
    )
    parser.add_argument("--task", default="ApplyPhDEmailS2LEnv")
    parser.add_argument(
        "--prefix",
        default="128k",
        help="output dir prefix, e.g. 128k for 128k-baseline-r2",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        nargs="+",
        help="only these rounds, default all that every mode finished",
    )
    parser.add_argument(
        "--figures",
        nargs="+",
        choices=("cost", "accuracy", "tokens"),
        default=("cost", "accuracy", "tokens"),
    )
    parser.add_argument("-o", "--output-dir", type=Path, required=True)
    args = parser.parse_args()

    rounds = {
        mode: load_rounds(args.results, f"{args.prefix}-{mode}", args.task)
        for mode in MODES
    }
    # Modes that have runs; only rounds all of them finished, so they stay paired
    rounds = {mode: r for mode, r in rounds.items() if r}
    common = sorted(set.intersection(*(set(r) for r in rounds.values())))
    if args.rounds:
        if missing := sorted(set(args.rounds) - set(common)):
            raise SystemExit(f"rounds {missing} are not finished in every mode")
        common = sorted(args.rounds)
    runs = {mode: [r for n in common for r in rounds[mode][n]] for mode in rounds}
    print(f"rounds used: {common}")
    for mode, rs in runs.items():
        print(f"{mode}: {len(rs)} runs, {sum(r['correct'] for r in rs)} correct")
    if "cost" in args.figures:
        plot_cost(runs, args.output_dir / "cost_correct_by_state")
    if "accuracy" in args.figures:
        plot_accuracy(runs, args.output_dir / "accuracy_by_state")
    if "tokens" in args.figures:
        plot_tokens(runs, args.output_dir / "tokens_correct_breakdown")


if __name__ == "__main__":
    main()
