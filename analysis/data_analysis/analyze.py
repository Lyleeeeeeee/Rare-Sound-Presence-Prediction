"""Describe official TRAIN/VAL metadata; no audio, training, or TEST analysis."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TASKS = ("glassbreak", "gunshot", "babycry")
NAMES = {"glassbreak": "Glass", "gunshot": "Gunshot", "babycry": "Baby cry"}
COLORS = {"train": "#193C52", "val": "#298C8C"}
EBRS = (-6, 0, 6)


def summarize(records):
    selected = [r for r in records if r["split"] in ("train", "val")]
    assert len({r["file"] for r in selected}) == len(selected), "Duplicate recording"
    rows, durations = [], []
    for task in TASKS:
        for split in ("train", "val"):
            clips = [r for r in selected if r["task"] == task and r["split"] == split]
            assert clips and {r["label"] for r in clips} == {0, 1}
            positive = [r for r in clips if r["label"] == 1]
            d = np.array([r["event_duration"] for r in positive], dtype=float)
            assert np.isfinite(d).all() and ((d > 0) & (d <= 30)).all()
            assert {r["ebr"] for r in positive} <= set(EBRS)
            row = dict(task=task, split=split, recordings=len(clips),
                       positive=len(positive), negative=len(clips)-len(positive),
                       positive_fraction=len(positive)/len(clips),
                       duration_mean_s=float(d.mean()), duration_median_s=float(np.median(d)),
                       duration_q25_s=float(np.quantile(d, .25)),
                       duration_q75_s=float(np.quantile(d, .75)),
                       duration_min_s=float(d.min()), duration_max_s=float(d.max()),
                       event_time_fraction=float(d.sum()/(30*len(clips))))
            row.update({f"ebr_{ebr}_count": sum(r["ebr"] == ebr for r in positive) for ebr in EBRS})
            assert sum(row[f"ebr_{ebr}_count"] for ebr in EBRS) == len(positive)
            rows.append(row)
            durations.append(d)
    return rows, durations


def plot_overview(rows, durations, out):
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 10,
                         "axes.labelsize": 10, "xtick.labelsize": 9,
                         "ytick.labelsize": 9, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.6), sharey=True,
                             gridspec_kw={"width_ratios": [1, 1.12]})
    y = np.array([5.6, 4.8, 3.6, 2.8, 1.6, .8])
    colors = [COLORS[r["split"]] for r in rows]
    axes[0].barh(y, 100, height=.6, color="#EDF0F2")
    axes[0].barh(y, [100*r["positive_fraction"] for r in rows], height=.6, color=colors)
    for pos, row in zip(y, rows):
        axes[0].text(25, pos, f"{row['positive']}/{row['recordings']}",
                     ha="center", va="center", color="white", fontsize=9)
    axes[0].set(yticks=y, yticklabels=[f"{NAMES[r['task']]} {r['split'].upper()}" for r in rows],
                xlim=(0, 100), xticks=[0, 50, 100], xlabel="Positive recordings (%)",
                title="(a) Recording labels")
    boxes = axes[1].boxplot(durations, positions=y, widths=.48, orientation="horizontal",
                            patch_artist=True, whis=(0, 100), showfliers=False,
                            manage_ticks=False, medianprops={"color": "#172B3A", "linewidth": 1.4},
                            whiskerprops={"color": "#8B979F"}, capprops={"color": "#8B979F"})
    for box, color in zip(boxes["boxes"], colors):
        box.set(facecolor=color, alpha=.65, edgecolor=color)
    axes[1].set(xlim=(0, 5.4), xticks=[0, 2, 4], xlabel="Annotated duration (s)",
                title="(b) Positive recordings only")
    for ax in axes:
        ax.set_ylim(.2, 6.2)
        ax.grid(axis="x", color="#DCE2E6", linewidth=.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    fig.subplots_adjust(left=.225, right=.99, top=.86, bottom=.2, wspace=.16)
    for ext in ("pdf", "png"):
        fig.savefig(out/f"data_overview.{ext}", dpi=220, bbox_inches="tight", pad_inches=.04)
    plt.close(fig)


def plot_ebr(rows, out):
    fig, ax = plt.subplots(figsize=(5.5, 2.2))
    colors = ("#557D95", "#B4C2CB", "#D47A45")
    for i, task in enumerate(TASKS):
        group = [r for r in rows if r["task"] == task]
        n = sum(r["positive"] for r in group)
        left = 0
        for ebr, color in zip(EBRS, colors):
            count = sum(r[f"ebr_{ebr}_count"] for r in group)
            width = 100*count/n
            ax.barh(i, width, left=left, height=.55, color=color,
                    label=(f"{ebr:+d} dB" if ebr else "0 dB") if i == 0 else None)
            ax.text(left+width/2, i, f"{count}", ha="center", va="center", fontsize=10)
            left += width
    ax.set(yticks=range(3), yticklabels=[NAMES[t] for t in TASKS], xlim=(0, 100),
           xticks=[0, 25, 50, 75, 100], xlabel="Positive recordings (%)",
           title="TRAIN + VAL: event-to-background ratio")
    ax.invert_yaxis()
    fig.legend(*ax.get_legend_handles_labels(), ncol=3, frameon=False,
               loc="upper center", bbox_to_anchor=(.57, 1.01),
               handlelength=1.1, columnspacing=1.1, fontsize=9)
    fig.subplots_adjust(left=.18, right=.99, bottom=.25, top=.72)
    for ext in ("pdf", "png"):
        fig.savefig(out/f"ebr_distribution.{ext}", dpi=220, bbox_inches="tight", pad_inches=.04)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path,
                        default=Path(__file__).resolve().parents[2]/"data/official30/manifest.json")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    rows, durations = summarize(json.loads(args.manifest.read_text()))
    args.out.mkdir(parents=True, exist_ok=True)
    metadata = dict(source_manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                    source="https://dcase.community/challenge2017/task-rare-sound-event-detection",
                    analyzed_splits=["train", "val"], recording_seconds=30,
                    duration_population="positive recordings only",
                    event_time_denominator="30 seconds times all recordings in each task/split",
                    temporal_metadata_usage="description only, not model supervision",
                    rows=rows)
    (args.out/"summary.json").write_text(json.dumps(metadata, indent=2)+"\n")
    with (args.out/"summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot_overview(rows, durations, args.out)
    plot_ebr(rows, args.out)
    print(f"Analyzed {sum(r['recordings'] for r in rows)} TRAIN/VAL recordings; outputs: {args.out}")


if __name__ == "__main__":
    main()
