"""Plot TEST recall and false-positive rate at VAL-selected thresholds."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


OUT = Path(__file__).parent / "figures" / "low_fpr_tradeoff.pdf"
MODELS = ["MLP", "CNN", "Lim", "Phan"]
COLORS = ["#718096", "#2A9D8F", "#4C78A8", "#E07A5F"]
RECALL = np.array([
    [67.02, 78.40],
    [67.33, 78.40],
    [78.27, 86.89],
    [75.29, 88.49],
])
FPR = np.array([
    [2.58, 7.20],
    [2.31, 7.29],
    [3.20, 7.69],
    [1.51, 6.49],
])


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.25), constrained_layout=True)
    for ax, operating_point, col in zip(axes, ["VAL1", "VAL5"], range(2)):
        for model, color, recall, fpr in zip(MODELS, COLORS, RECALL[:, col], FPR[:, col]):
            ax.scatter(fpr, recall, s=38, color=color, edgecolor="white",
                       linewidth=0.5, zorder=3, label=model)
            ax.annotate(model, (fpr, recall), xytext=(4, 3),
                        textcoords="offset points", fontsize=7)
        ax.set_title(f"Threshold selected at {operating_point} VAL FPR")
        ax.set_xlabel("TEST false-positive rate (%)")
        ax.set_ylabel("TEST recall (%)")
        ax.set_xlim(0, 9)
        ax.set_ylim(60, 94)
        ax.grid(color="#E6ECEF", linewidth=0.6)
        ax.set_axisbelow(True)
    fig.savefig(OUT, bbox_inches="tight")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
