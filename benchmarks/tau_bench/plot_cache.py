import argparse
from pathlib import Path

import matplotlib.pyplot as plt

import plot_usage as usage


def main() -> None:
    parser = argparse.ArgumentParser(description="Cumulative cache-hit and cache-miss input tokens of one task")
    parser.add_argument("task_id", type=int)
    parser.add_argument("log_dirs", nargs="+", type=Path, help="tau-bench log dirs")
    parser.add_argument("--labels", nargs="+", help="Series names, default the dir names")
    parser.add_argument("--trial", type=int, default=0)
    parser.add_argument("-o", "--output", type=Path, required=True, help="PNG path, a PDF is saved beside it")
    args = parser.parse_args()
    labels = args.labels or [p.name for p in args.log_dirs]

    fig, (hit_ax, miss_ax) = plt.subplots(1, 2, figsize=(10, 4.0))
    handles = []
    ends = {hit_ax: [], miss_ax: []}
    offload_steps = set()
    for line, label, log_dir in zip(usage.STYLES, labels, args.log_dirs):
        calls, _, offloaded = usage.load_run(log_dir, args.task_id, args.trial)
        offload_steps.update(i for i in offloaded if i <= len(calls))
        steps = list(range(1, len(calls) + 1))
        hit = usage.cumulative([c["cached_tokens"] / 1e3 for c in calls])
        miss = usage.cumulative([(c["prompt_tokens"] - c["cached_tokens"]) / 1e3 for c in calls])
        hit_ax.plot(steps, hit, label=label, **line)
        handles.append(miss_ax.plot(steps, miss, label=label, **line)[0])
        ends[hit_ax].append((steps[-1], hit[-1]))
        ends[miss_ax].append((steps[-1], miss[-1]))

    for ax in (hit_ax, miss_ax):
        for step in sorted(offload_steps):
            ax.axvline(step, color=usage.OFFLOAD_COLOR, linestyle="--", linewidth=0.9, zorder=1)
            ax.annotate(
                "offload",
                (step, 1),
                xycoords=("data", "axes fraction"),
                xytext=(4, -16),
                textcoords="offset points",
                color=usage.OFFLOAD_COLOR,
                fontsize=12,
            )

    usage.style(hit_ax, "(a)", r"Cache-hit input tokens ($\times 10^3$)")
    usage.style(miss_ax, "(b)", r"Cache-miss input tokens ($\times 10^3$)")
    if len(handles) >= 2:
        # tvoffload, the second series, against the baseline
        last = max(step for step, _ in ends[miss_ax])
        for ax in (hit_ax, miss_ax):
            reference, value = ends[ax][0][1], ends[ax][1][1]
            if abs(value - reference) / reference > 0.02:
                usage.mark_gap(ax, last + 0.6, reference, value)
            else:
                # Too close for an arrow, label the line end instead
                change = f"{(value - reference) / reference:+.1%}".replace("-", "−")
                ax.annotate(
                    change,
                    (last + 0.6, value),
                    xytext=(0, -10),
                    textcoords="offset points",
                    ha="center",
                    va="top",
                    color=usage.ACCENT,
                    fontsize=13,
                )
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
