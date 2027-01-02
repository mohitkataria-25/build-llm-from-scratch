"""Draw the training curves for the saved GRPO runs.

    python plotRuns.py     # writes results/grpo_runs/curves.png
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = Path(__file__).parent / "results" / "grpo_runs"
INK, SOFT, GRID, LINE = "#17161d", "#55525f", "#e3e1ea", "#6a4be0"


def load(path):
    with path.open(encoding="utf-8") as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def main():
    files = sorted(RUNS.glob("run*.csv"))
    measures = [("reward_avg", "Average reward", (-.08, 1.15)),
                ("loss", "Loss", (-22, 14)),
                ("avg_response_len", "Answer length (tokens)", (0, 285))]
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": SOFT,
                         "xtick.color": SOFT, "ytick.color": SOFT})
    fig, axes = plt.subplots(3, len(files), figsize=(11, 7.2), sharey="row", squeeze=False)
    for col, path in enumerate(files):
        rows = load(path)
        number, date = path.stem.split("_")[:2]
        axes[0][col].set_title(f"Run {number[3:]}, {date}", loc="left", color=INK)
        for ax, (key, label, limits) in zip(axes[:, col], measures):
            steps = [r["step"] for r in rows]
            values = [r[key] for r in rows]
            if key == "reward_avg":
                ax.vlines(steps, 0, values, color=LINE, lw=2)
                ax.plot([s for s, v in zip(steps, values) if v], [v for v in values if v], "o", color=LINE, ms=7)
                ax.axhline(0, color=SOFT, lw=.8)
            else:
                ax.plot(steps, values, color=LINE, lw=2)
            if key == "avg_response_len":
                ax.axhline(256, color=SOFT, lw=1, ls="--")
                if col == 0:
                    ax.text(1, 262, "256-token limit", fontsize=8.5, color=SOFT)
            ax.set(ylim=limits, xlim=(0, 26), xticks=range(5, 26, 5))
            ax.grid(axis="y", color=GRID, lw=.8)
            ax.set_axisbelow(True)
            ax.spines[["top", "right", "left"]].set_visible(False)
            if col == 0:
                ax.set_ylabel(label)
        axes[-1][col].set_xlabel("Training step")
    fig.suptitle("Most steps earned no reward, so there was little to learn from", x=.01, ha="left", fontsize=14)
    fig.tight_layout()
    fig.savefig(RUNS / "curves.png", dpi=160)


if __name__ == "__main__":
    main()
