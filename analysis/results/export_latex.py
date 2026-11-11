"""Export the two four-baseline LaTeX tables from the verified metrics CSV."""
import argparse
from pathlib import Path

from plot_results import MODELS, TASKS, read_metrics


def tables(metrics):
    names = {'mlp_2017': 'MLP', 'cnn_2017': 'CNN',
             'lim_1d_crnn': 'Lim 1D-CRNN', 'phan_dnn': 'Phan-DNN'}
    lines = [
        r'\begin{table}[!htbp]\centering\scriptsize',
        r'\caption{TEST presence scores (percent; higher is better). All four are presence-only adaptations.}\label{tab:presence-results}',
        r'\resizebox{\linewidth}{!}{\begin{tabular}{lrrrrrrr}\toprule',
        r'Model & Glass & Gunshot & Baby cry & Macro Acc. & Macro F1 & Macro AP & Macro AUROC\\',
        r' & Acc. & Acc. & Acc. & (mean $\pm$ SD) & & & \\\midrule',
    ]
    for model in MODELS:
        macro = metrics[model, 'macro']
        cells = [names[model]] + [f"{100*metrics[model, task]['accuracy']:.2f}" for task in TASKS]
        cells += [f"{100*macro['accuracy']:.2f} $\\pm$ {100*macro['accuracy_sd']:.2f}"]
        cells += [f'{100*macro[k]:.2f}' for k in ['f1', 'ap', 'auroc']]
        lines.append(' & '.join(cells) + r'\\')
    lines += [r'\bottomrule\end{tabular}}\end{table}',
              r'\begin{table}[!htbp]\centering\scriptsize',
              r'\caption{VAL1/VAL5 thresholds target at most 1\%/5\% VAL FPR. Entries show realized TEST recall and FPR (percent).}\label{tab:low-fpr-results}',
              r'\begin{tabular}{lrrrr}\toprule',
              r'Model & VAL1 Recall & VAL1 FPR & VAL5 Recall & VAL5 FPR\\\midrule']
    for model in MODELS:
        macro = metrics[model, 'macro']
        cells = [names[model]] + [f'{100*macro[k]:.2f}' for k in
                 ['val1_recall', 'val1_fpr', 'val5_recall', 'val5_fpr']]
        lines.append(' & '.join(cells) + r'\\')
    lines.append(r'\bottomrule\end{tabular}\end{table}')
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path(__file__).resolve().parents[2]/'results')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output = args.output or args.results/'latex/baseline_tables.tex'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(tables(read_metrics(args.results/'metrics.csv')))
    print(f'Wrote {output}')


if __name__ == '__main__':
    main()
