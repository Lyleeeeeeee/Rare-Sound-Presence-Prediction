"""Summarize configured models from saved clip-presence predictions."""

import argparse
import csv
import json
import numpy as np

from ..runtime import CFG, PATHS

from ..models import AVAILABLE_MODEL_SPECS, ADDITIONAL_MODEL_SPECS

METHODS = {name: AVAILABLE_MODEL_SPECS[name].label for name in CFG['models']}
TASKS = ["glassbreak", "gunshot", "babycry"]
METRICS = [
    "accuracy",
    "f1",
    "ap",
    "auroc",
    "val1_recall",
    "val1_fpr",
    "val5_recall",
    "val5_fpr",
]


def extract(record):
    metrics = record["metrics"]
    operating = metrics["operating"]
    return {
        "accuracy": operating["accuracy"]["accuracy"],
        "f1": operating["accuracy"]["f1"],
        "ap": metrics["ap"],
        "auroc": metrics["auroc"],
        "val1_recall": operating["val1"]["recall"],
        "val1_fpr": operating["val1"]["fpr"],
        "val5_recall": operating["val5"]["recall"],
        "val5_fpr": operating["val5"]["fpr"],
    }


def summarize(task_results, methods=None):
    methods = METHODS if methods is None else methods
    rows = []
    for task in TASKS:
        actual = [(r["model"], r["seed"]) for r in task_results[task]["results"]]
        expected = [(name, seed) for name in methods for seed in [0, 1, 2]]
        if len(actual) != len(expected) or set(actual) != set(expected):
            raise ValueError(f"Expected configured models and seeds0/1/2: {task}")
    for method in methods:
        by_task = {}
        for task in TASKS:
            records = [
                record
                for record in task_results[task]["results"]
                if record["model"] == method
            ]
            if not records or len({r["seed"] for r in records}) != len(records):
                raise ValueError(f"Missing or duplicate runs: {task}/{method}")
            by_task[task] = {record["seed"]: extract(record) for record in records}
        seed_sets = [set(by_task[task]) for task in TASKS]
        if any(seeds != seed_sets[0] for seeds in seed_sets):
            raise ValueError(f"Class/seed coverage differs: {method}")
        seeds = sorted(seed_sets[0], key=lambda seed: -1 if seed is None else seed)
        for task in TASKS + ["macro"]:
            values = []
            for seed in seeds:
                if task == "macro":
                    values.append(
                        [
                            np.mean([by_task[t][seed][metric] for t in TASKS])
                            for metric in METRICS
                        ]
                    )
                else:
                    values.append([by_task[task][seed][metric] for metric in METRICS])
            values = np.asarray(values, dtype=float)
            row = {"model": method, "task": task, "seeds": len(seeds)}
            for index, metric in enumerate(METRICS):
                row[metric] = float(values[:, index].mean())
                if metric in ["accuracy", "f1", "ap", "auroc"]:
                    row[metric + "_sd"] = (
                        float(values[:, index].std(ddof=1)) if len(seeds) > 1 else None
                    )
            rows.append(row)
    return rows


def write_report(rows, output, methods=None):
    methods = METHODS if methods is None else methods
    output.mkdir(parents=True, exist_ok=True)
    fields = ["model", "task", "seeds"]
    for metric in METRICS:
        fields.append(metric)
        if metric in ["accuracy", "f1", "ap", "auroc"]:
            fields.append(metric + "_sd")
    with (output / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    lookup = {(row["model"], row["task"]): row for row in rows}
    lines = [
        "# Official 30-second presence prediction",
        "",
        "All values are percentages. Results average three independent seeds (0/1/2); they are not an ensemble.",
        "",
        "| Method | Glass accuracy | Gunshot accuracy | Baby cry accuracy | Macro accuracy | Macro F1 | Macro AP | Macro AUROC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method, label in methods.items():
        macro = lookup[method, "macro"]
        cells = [f"{100 * lookup[method, task]['accuracy']:.2f}" for task in TASKS]
        accuracy = f"{100 * macro['accuracy']:.2f}"
        if macro["accuracy_sd"] is not None:
            accuracy += f" +/- {100 * macro['accuracy_sd']:.2f}"
        cells += [accuracy] + [
            f"{100 * macro[metric]:.2f}" for metric in ["f1", "ap", "auroc"]
        ]
        lines.append("| " + label + " | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Low false-positive operating points",
        "",
        "VAL1 and VAL5 thresholds are selected on validation data at at most 1% and 5% FPR. The CSV reports both TEST recall and the actual TEST FPR; the validation constraint is not guaranteed on TEST.",
        "",
        "| Method | VAL1 TEST recall / FPR | VAL5 TEST recall / FPR |",
        "|---|---:|---:|",
    ]
    for method, label in methods.items():
        macro = lookup[method, "macro"]
        points = [
            f"{100 * macro[f'val{budget}_recall']:.2f} / {100 * macro[f'val{budget}_fpr']:.2f}"
            for budget in [1, 5]
        ]
        lines.append("| " + label + " | " + " | ".join(points) + " |")
    (output / "summary.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--snapshot",
        action="store_true",
        help="Use the included selected-method predictions",
    )
    from pathlib import Path
    parser.add_argument("--out", type=Path, help="Report output directory")
    parser.add_argument('--additional', action='store_true', help='Use preserved A/D/F snapshot results')
    args = parser.parse_args()
    if args.additional and not args.snapshot:
        parser.error('--additional requires --snapshot; use configs/additional.json for fresh runs')
    methods = ({name: spec.label for name, spec in ADDITIONAL_MODEL_SPECS.items()}
               if args.additional else METHODS)
    tasks = {}
    for task in TASKS:
        path = (
            PATHS.root / ("results/additional/predictions" if args.additional else "results/predictions") / f"{task}.json"
            if args.snapshot
            else PATHS.run_dir / "predictions" / f"{task}.json"
        )
        tasks[task] = json.loads(path.read_text())
    rows = summarize(tasks, methods=methods)
    output = args.out or PATHS.run_dir / ('additional_reports' if args.additional else 'reports')
    write_report(rows, output, methods=methods)
    print(
        f"Wrote {len(methods)} methods / {len(rows)} class-and-macro rows to {output}"
    )


if __name__ == "__main__":
    main()
