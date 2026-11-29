import argparse
import json
import statistics
from pathlib import Path

import matplotlib.pyplot as plt

# Shares the paper style, ACCENT and load conventions of the per-task curves
from plot_usage import ACCENT


def load_results(log_dir: Path) -> dict[int, list[dict]]:
    """Runs of the latest tau-bench result file, by task id"""
    result_file = max(log_dir.glob("*.json"), key=lambda p: p.stat().st_mtime)
    runs: dict[int, list[dict]] = {}
    for result in json.loads(result_file.read_text()):
        if "usage" in result["info"]:
            runs.setdefault(result["task_id"], []).append(result)
    return runs


def summarize(baseline: list[dict], offload: list[dict]) -> dict:
    """Mean cost change of offload against baseline, with a delta-method error"""
    base = [r["info"]["usage"]["agent"]["cost"] for r in baseline]
    off = [r["info"]["usage"]["agent"]["cost"] for r in offload]
    b, o = statistics.mean(base), statistics.mean(off)
    var = statistics.variance(off) / len(off) + (o / b) ** 2 * statistics.variance(base) / len(base)
    return {
        "change": o / b - 1,
        "error": var**0.5 / b,
        "base_reward": statistics.mean(r["reward"] for r in baseline),
        "off_reward": statistics.mean(r["reward"] for r in offload),
        "offloads": statistics.mean(r["info"]["tools"]["offloaded"] for r in offload),
        "always_cheaper": max(off) < min(base),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Per-task cost change of tvoffload over baseline")
    parser.add_argument("baseline", type=Path, help="tau-bench log dir of the baseline")
    parser.add_argument("offload", type=Path, help="tau-bench log dir of tvoffload")
    parser.add_argument("-o", "--output", type=Path, required=True, help="PNG path, a PDF is saved beside it")
    args = parser.parse_args()

    baseline, offload = load_results(args.baseline), load_results(args.offload)
    rows = {
        task: summarize(baseline[task], offload[task])
        for task in sorted(baseline.keys() & offload.keys())
        if len(baseline[task]) > 1 and len(offload[task]) > 1
    }
    order = sorted(rows, key=lambda task: rows[task]["change"], reverse=True)
    for task in order:
        r = rows[task]
        print(
            f"task {task:3}: cost {r['change']:+.1%} (±{r['error']:.1%}) "
            f"reward {r['base_reward']:.2f} -> {r['off_reward']:.2f} "
            f"offloads/run {r['offloads']:.1f} always cheaper {r['always_cheaper']}"
        )

    fig, ax = plt.subplots(figsize=(10, 3.6))
    positions = range(len(order))
    # tvoffload wins when it is cheaper and does no worse on reward
    wins = [rows[t]["change"] < 0 and rows[t]["off_reward"] >= rows[t]["base_reward"] for t in order]
    ax.bar(
        positions,
        [rows[t]["change"] * 100 for t in order],
        yerr=[rows[t]["error"] * 100 for t in order],
        color=[ACCENT if win else "0.75" for win in wins],
        width=0.7,
        error_kw={"elinewidth": 0.9, "capsize": 2.5, "ecolor": "0.25"},
    )
    ax.axhline(0, color="black", linewidth=0.9)
    ax.set_xticks(list(positions), [str(t) for t in order])
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.set_xlabel("tau-bench retail task")
    ax.set_ylabel("Agent cost change (%)")
    fig.tight_layout()
    fig.savefig(args.output, dpi=300)
    fig.savefig(args.output.with_suffix(".pdf"))
    print(f"saved {args.output} and {args.output.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
