"""Plot the reported TEST metrics as a compact two-panel comparison."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


OUT = Path(__file__).parent / "figures" / "test_metrics.pdf"
MODELS = ["MLP", "CNN", "Lim", "Phan"]
COLORS = ["#718096", "#2A9D8F", "#4C78A8", "#E07A5F"]
CLASS_ACC = np.array([
    [92.80, 83.60, 83.13],
    [93.80, 73.80, 92.87],
    [90.47, 85.73, 92.53],
    [92.53, 88.67, 93.07],
])
MACRO = np.array([
    [86.51, 85.42, 94.63, 93.61],
    [86.82, 86.88, 92.47, 92.66],
    [89.58, 89.30, 96.51, 96.04],
    [91.42, 91.27, 97.28, 96.76],
])
ACC_SD = np.array([0.78, 4.28, 1.08, 0.42])


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.35), constrained_layout=True)
    x = np.arange(3)
    width = .18
    for i, (model, color) in enumerate(zip(MODELS, COLORS)):
        axes[0].bar(x + (i - 1.5) * width, CLASS_ACC[i], width,
                    label=model, color=color)
    axes[0].set_xticks(x, ["Glass", "Gunshot", "Baby cry"])
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_ylim(65, 100)
    axes[0].set_title("Per-class accuracy")
    axes[0].legend(frameon=False, ncol=4, loc="upper center",
                   bbox_to_anchor=(0.5, -0.20))
    axes[0].grid(axis="y", color="#E6ECEF", linewidth=.6)
    axes[0].set_axisbelow(True)

    x = np.arange(4)
    for i, (model, color) in enumerate(zip(MODELS, COLORS)):
        axes[1].plot(x, MACRO[i], marker="o", markersize=3.5,
                     linewidth=1.4, label=model, color=color)
    for i in range(len(MODELS)):
        axes[1].errorbar(0, MACRO[i, 0], yerr=ACC_SD[i], fmt="none",
                         ecolor=COLORS[i], capsize=2)
    axes[1].set_xticks(x, ["Accuracy", "F1", "AP", "AUROC"])
    axes[1].set_ylabel("Macro score (%)")
    axes[1].set_ylim(80, 100)
    axes[1].set_title("Aggregate metrics")
    axes[1].grid(axis="y", color="#E6ECEF", linewidth=.6)
    axes[1].set_axisbelow(True)
    fig.savefig(OUT, bbox_inches="tight")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
