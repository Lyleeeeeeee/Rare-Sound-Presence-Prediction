"""Render the four-baseline training and TEST figures from saved CSV data."""
import argparse
import csv
from pathlib import Path

import numpy as np

MODELS = {
    'mlp_2017': ('MLP', '#587d9b'),
    'cnn_2017': ('CNN', '#ba803c'),
    'lim_1d_crnn': ('Lim', '#8a6aa1'),
    'phan_dnn': ('Phan-DNN', '#3c8a75'),
}
TASKS = ['glassbreak', 'gunshot', 'babycry']


def read_curves(path):
    with Path(path).open() as stream:
        rows = list(csv.DictReader(stream))
    groups = {}
    for model in MODELS:
        selected = sorted([r for r in rows if r['model'] == model], key=lambda r: int(r['update']))
        if [int(r['update']) for r in selected] != list(range(24, 361, 24)):
            raise ValueError(f'Incomplete checkpoints for {model}')
        if any(int(r['runs']) != 9 for r in selected):
            raise ValueError(f'Expected nine class/seed runs for {model}')
        points = []
        for row in selected:
            point = {key: float(value) for key, value in row.items() if key != 'model'}
            if not all(np.isfinite(list(point.values()))) or min(point.values()) < 0:
                raise ValueError(f'Invalid curve values for {model}')
            if not 0 <= point['val_ap_mean'] <= 1:
                raise ValueError(f'Invalid AP for {model}')
            points.append(point)
        groups[model] = points
    return groups


def read_metrics(path):
    with Path(path).open() as stream:
        rows = list(csv.DictReader(stream))
    selected = {}
    for model in MODELS:
        for task in TASKS + ['macro']:
            matches = [r for r in rows if r['model'] == model and r['task'] == task]
            if len(matches) != 1 or int(matches[0]['seeds']) != 3:
                raise ValueError(f'Expected three-seed summary for {model}/{task}')
            row = matches[0]
            selected[model, task] = {key: float(value) for key, value in row.items()
                                     if key not in ['model', 'task'] and value != ''}
    return selected


def export(fig, output, name):
    fig.savefig(output / f'{name}.pdf', bbox_inches='tight')
    fig.savefig(output / f'{name}.png', dpi=220, bbox_inches='tight')


def training_figure(plt, curves, output):
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 1.7), layout='constrained')
    for ax, metric, title in zip(axes, ['train_bce', 'val_ap'], ['Training BCE', 'Validation AP']):
        for model, (label, color) in MODELS.items():
            points = curves[model]
            x = np.array([r['update'] for r in points])
            mean = np.array([r[metric+'_mean'] for r in points])
            sd = np.array([r[metric+'_sd'] for r in points])
            lower = np.maximum(mean - sd, 0)
            upper = np.minimum(mean + sd, 1) if metric == 'val_ap' else mean + sd
            ax.plot(x, mean, color=color, lw=1.4, label=label)
            ax.fill_between(x, lower, upper, color=color, alpha=.09, linewidth=0)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel('Optimizer updates', fontsize=8)
        ax.set_xticks([24, 120, 240, 360])
        ax.tick_params(labelsize=8)
        ax.grid(axis='y', alpha=.15, linewidth=.5)
    axes[0].legend(frameon=False, ncol=2, fontsize=8, loc='upper right')
    axes[0].set_ylim(bottom=0)
    minimum = min(p['val_ap_mean']-p['val_ap_sd'] for points in curves.values() for p in points)
    axes[1].set_ylim(max(0, minimum-.03), 1.02)
    export(fig, output, 'training_curves')
    plt.close(fig)


def performance_figure(plt, metrics, output):
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 1.7), layout='constrained')
    positions = np.arange(3)
    width = .18
    for index, (model, (label, color)) in enumerate(MODELS.items()):
        means = [100*metrics[model, task]['accuracy'] for task in TASKS]
        sd = [100*metrics[model, task]['accuracy_sd'] for task in TASKS]
        axes[0].bar(positions+(index-1.5)*width, means, width, yerr=sd,
                    color=color, label=label, capsize=1.5,
                    error_kw={'elinewidth': .6, 'ecolor': '#535353'})
        macro = metrics[model, 'macro']
        keys = ['accuracy', 'f1', 'ap', 'auroc']
        axes[1].errorbar(np.arange(4), [100*macro[k] for k in keys],
                         yerr=[100*macro[k+'_sd'] for k in keys],
                         color=color, lw=1.2, marker='o', markersize=2.8,
                         capsize=1.5, elinewidth=.6)
    axes[0].set_xticks(positions, ['Glass', 'Gunshot', 'Baby cry'])
    axes[1].set_xticks(np.arange(4), ['Acc.', 'F1', 'AP', 'AUROC'])
    axes[0].set_title('Per-class accuracy', fontsize=10)
    axes[1].set_title('Macro metrics', fontsize=10)
    axes[0].set_ylabel('Accuracy (%)', fontsize=8)
    axes[1].set_ylabel('Score (%)', fontsize=8)
    axes[0].legend(frameon=False, ncol=2, fontsize=8, loc='lower right')
    axes[0].set_ylim(50, 101)
    minimum = min(100*(metrics[m, 'macro'][k]-metrics[m, 'macro'][k+'_sd'])
                  for m in MODELS for k in ['accuracy', 'f1', 'ap', 'auroc'])
    axes[1].set_ylim(max(0, 5*np.floor(minimum/5)-5), 101)
    for ax in axes:
        ax.tick_params(labelsize=8)
        ax.grid(axis='y', alpha=.15, linewidth=.5)
        ax.set_axisbelow(True)
    export(fig, output, 'test_metrics')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path(__file__).resolve().parents[2]/'results')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    curves = read_curves(args.results/'training_curves.csv')
    metrics = read_metrics(args.results/'metrics.csv')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'ps.fonttype': 42})
    output = args.output or args.results/'figures'
    output.mkdir(parents=True, exist_ok=True)
    training_figure(plt, curves, output)
    performance_figure(plt, metrics, output)
    print(f'Wrote both four-model figures to {output}')


if __name__ == '__main__':
    main()
