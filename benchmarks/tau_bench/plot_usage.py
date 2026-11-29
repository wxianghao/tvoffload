import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, MaxNLocator

# Series styles in --labels order: the reference method recedes in gray, tvoffload is the
# highlighted accent, a third run in a second hue
ACCENT = "#2a78d6"
STYLES = [
    {"color": "0.6", "linewidth": 1.8, "zorder": 2},
    {"color": ACCENT, "linewidth": 2.4, "zorder": 3},
    {"color": "#1baf7a", "linewidth": 1.8, "zorder": 2},
]
OFFLOAD_COLOR = "0.5"

# Paper style: serif text, black box, inward major and minor ticks on all sides, no grid
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 13,
        "axes.labelsize": 14,
        "axes.linewidth": 1.2,
        "legend.fontsize": 13,
        "xtick.labelsize": 13,
        "ytick.labelsize": 13,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 5,
        "ytick.major.size": 5,
        "xtick.minor.size": 2.5,
        "ytick.minor.size": 2.5,
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
    }
)


def load_run(log_dir: Path, task_id: int, trial: int) -> tuple[list[dict], float, list[int]]:
    """Agent calls of one run in the latest tau-bench result file, its reward, and the
    calls that first saw an offloaded output"""
    result_file = max(log_dir.glob("*.json"), key=lambda p: p.stat().st_mtime)
    for result in json.loads(result_file.read_text()):
        if result["task_id"] == task_id and result["trial"] == trial:
            offloaded = []
            calls = 0
            for message in result["traj"]:
                if message.get("role") == "assistant":
                    calls += 1
                content = message.get("content")
                if message.get("role") == "tool" and str(content).startswith('{"tvoffload":{"ref"'):
                    offloaded.append(calls + 1)
            return result["info"]["usage"]["agent"]["per_call"], result["reward"], offloaded
    raise LookupError(f"no task {task_id} trial {trial} in {result_file}")


def cumulative(values: list[float]) -> list[float]:
    total = 0
    out = []
    for value in values:
        total += value
        out.append(total)
    return out


def style(ax, panel: str, ylabel: str) -> None:
    ax.set_xlabel("Agent call")
    ax.set_ylabel(ylabel)
    ax.text(0, 1.03, panel, transform=ax.transAxes, fontsize=14)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.xaxis.set_minor_locator(AutoMinorLocator(3))
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)


def mark_gap(ax, x: float, reference: float, value: float) -> None:
    """Double arrow at x between two line ends, labelled with the change from reference"""
    arrow = {"arrowstyle": "<->", "color": ACCENT, "linewidth": 1.2, "shrinkA": 0, "shrinkB": 0}
    ax.annotate("", xy=(x, value), xytext=(x, reference), arrowprops=arrow)
    change = f"{(value - reference) / reference:+.1%}".replace("-", "\u2212")
    # Below the lower end, where the rising lines leave the corner empty
    ax.annotate(
        change,
        (x, min(value, reference)),
        xytext=(0, -6),
        textcoords="offset points",
        ha="center",
        va="top",
        color=ACCENT,
        fontsize=13,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Cumulative agent tokens and cost of one task")
    parser.add_argument("task_id", type=int)
    parser.add_argument("log_dirs", nargs="+", type=Path, help="tau-bench log dirs")
    parser.add_argument("--labels", nargs="+", help="Series names, default the dir names")
    parser.add_argument("--trial", type=int, default=0)
    parser.add_argument("-o", "--output", type=Path, required=True, help="PNG path, a PDF is saved beside it")
    args = parser.parse_args()
    labels = args.labels or [p.name for p in args.log_dirs]

    fig, (tokens_ax, cost_ax) = plt.subplots(1, 2, figsize=(10, 4.0))
    handles = []
    ends = []
    offload_steps = set()
    for line, label, log_dir in zip(STYLES, labels, args.log_dirs):
        calls, _, offloaded = load_run(log_dir, args.task_id, args.trial)
        offload_steps.update(i for i in offloaded if i <= len(calls))
        steps = list(range(1, len(calls) + 1))
        tokens = cumulative([(c["prompt_tokens"] + c["completion_tokens"]) / 1e3 for c in calls])
        cost = cumulative([c["cost"] * 1e3 for c in calls])
        tokens_ax.plot(steps, tokens, label=label, **line)
        handles.append(cost_ax.plot(steps, cost, label=label, **line)[0])
        ends.append((steps[-1], cost[-1]))

    for ax in (tokens_ax, cost_ax):
        for step in sorted(offload_steps):
            ax.axvline(step, color=OFFLOAD_COLOR, linestyle="--", linewidth=0.9, zorder=1)
            ax.annotate(
                "offload",
                (step, 1),
                xycoords=("data", "axes fraction"),
                xytext=(4, -16),
                textcoords="offset points",
                color=OFFLOAD_COLOR,
                fontsize=12,
            )

    style(tokens_ax, "(a)", r"Cumulative tokens ($\times 10^3$)")
    style(cost_ax, "(b)", r"Cumulative cost ($\times 10^{-3}$ USD)")
    if len(ends) >= 2:
        # tvoffload, the second series, against the baseline
        last = max(step for step, _ in ends)
        mark_gap(cost_ax, last + 0.6, ends[0][1], ends[1][1])
        for ax in (tokens_ax, cost_ax):
            ax.set_xlim(right=last + 2.4)
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=len(handles),
        frameon=True,
        fancybox=False,
        edgecolor="black",
        framealpha=1,
        handlelength=2.6,
        columnspacing=2.0,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(args.output, dpi=300)
    fig.savefig(args.output.with_suffix(".pdf"))
    print(f"saved {args.output} and {args.output.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
