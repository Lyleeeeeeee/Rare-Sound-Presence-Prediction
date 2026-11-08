"""Empirical duration profiles and a30-second recording-length reference."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

TASKS = ['glassbreak', 'gunshot', 'babycry']


NAMES = {'glassbreak': 'Glass breaking', 'gunshot': 'Gunshot', 'babycry': 'Baby crying'}


COLORS = {'train': '#193C52', 'val': '#298C8C'}


def empirical_profile(durations):
    edges = np.round(np.arange(0, 6.00001, .2), 8)
    counts, _ = np.histogram(np.round(durations, 8), bins=edges)
    if counts.sum() != len(durations):
        raise ValueError('The plotted range must include every duration')
    return edges, counts / len(durations)


def canvas(groups):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'pdf.fonttype': 42, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.spines.left': False,
                         'axes.spines.bottom': False, 'text.color': '#172F3E',
                         'axes.labelcolor': '#172F3E', 'xtick.color': '#627782'})
    fig = plt.figure(figsize=(6.5, 3.9), facecolor='white')
    fig.text(.04, .963, 'Short events in 30-second recordings', fontsize=14, weight='bold')
    n = sum(len(values) for values in groups.values())
    fig.text(.04, .921, f'Official TRAIN + VAL  |  {n:,} positive mixtures', fontsize=9.5, color='#627782')
    maximum = max(float(values.max()) for values in groups.values())
    ref = fig.add_axes([.28, .785, .67, .085])
    ref.set(xlim=(0, 30), ylim=(0, 1), yticks=[], xticks=[0, 5, 10, 20, 30])
    ref.tick_params(axis='x', labelsize=9, length=0, pad=5)
    ref.barh(.30, 30, height=.28, color='#E9EEF1', edgecolor='none')
    ref.barh(.30, maximum, height=.28, color='#298C8C', edgecolor='none')
    ref.text(30, .85, 'Full recording: 30 s', ha='right', va='center', fontsize=9.7, color='#627782')
    ref.annotate(f'Max target: {maximum:.2f} s ({maximum/30:.0%})',
                 xy=(maximum, .43), xytext=(7.0, .85), va='center', fontsize=9.3,
                 arrowprops=dict(arrowstyle='-', color='#298C8C', lw=.9), color='#193C52')
    fig.text(.04, .815, 'Length\nreference', fontsize=10.4, weight='bold', va='center')
    heading = 'Duration distributions, enlarged'
    fig.text(.28, .700, heading, fontsize=10.4, weight='bold')
    legend = [Line2D([0], [0], color=COLORS[s], lw=2.5, label=s.upper()) for s in ['train', 'val']]
    fig.legend(handles=legend, loc='center right', bbox_to_anchor=(.965, .663),
               frameon=False, ncol=2, fontsize=8.8, handlelength=1.3, columnspacing=1.1)
    axes = []
    for task, y in zip(TASKS, [.495, .325, .155]):
        ax = fig.add_axes([.28, y, .67, .13])
        ax.set(xlim=(0, 6), xticks=np.arange(7), yticks=[])
        ax.set_axisbelow(True)
        ax.grid(axis='x', color='#E6EBEE', lw=.7)
        ax.tick_params(axis='x', length=0, labelsize=9, pad=6,
                       labelbottom=task == TASKS[-1])
        fig.text(.04, y + .075, NAMES[task], fontsize=10.2, weight='bold', va='center')
        counts = f"n = {len(groups[task, 'train'])} / {len(groups[task, 'val'])}"
        fig.text(.04, y + .034, counts, fontsize=8.6, color='#627782', va='center')
        axes.append(ax)
    axes[-1].set_xlabel('Annotated target duration (seconds)', labelpad=7, fontsize=10.2)
    fig.text(.28, .663, 'TRAIN above / VAL below', fontsize=8.5, color='#627782', va='center')
    return fig, axes


def plot_profiles(groups, output):
    fig, axes = canvas(groups)
    limit = max(float(empirical_profile(d)[1].max()) for d in groups.values()) * 1.12
    for task, ax in zip(TASKS, axes):
        ax.set_ylim(-limit, limit)
        ax.axhline(0, color='#AAB8C0', lw=.65)
        for split, sign, label_y in [('train', 1, .83), ('val', -1, .16)]:
            durations = groups[task, split]
            edges, probability = empirical_profile(durations)
            color = COLORS[split]
            ax.stairs(sign * probability, edges, baseline=0, fill=True,
                      alpha=.28, color=color, linewidth=0)
            ax.stairs(sign * probability, edges, color=color, linewidth=1.15)
            median = float(np.median(durations))
            index = min(np.searchsorted(edges, median, side='right') - 1, len(probability) - 1)
            height = sign * probability[index]
            ax.plot([median, median], [0, height], color=color, lw=.9, ls=(0, (2, 2)))
            ax.plot(median, height, 'o', ms=4, color='white', markeredgecolor=color, markeredgewidth=1.2)
            ax.text(.985, label_y, f'Median {median:.2f} s', transform=ax.transAxes,
                    ha='right', va='center', color=color, fontsize=9.2)
    fig.text(.04, .012, 'Height = fraction per 0.2 s bin; same scale. Dots = medians.',
             fontsize=8.0, color='#627782')
    save(fig, output, 'target_duration')


def save(fig, output, name):
    for extension in ['png', 'pdf']:
        fig.savefig(output / f'{name}.{extension}', dpi=220, facecolor='white')
    plt.close(fig)


def plot_overview(records, groups, output):
    """Keep the original label-balance panel, replace boxes with split profiles."""
    fig = plt.figure(figsize=(6.5, 3.25), facecolor='white')
    fig.text(.04, .94, 'Rare targets in 30-second recordings', fontsize=12.2, weight='bold')
    fig.text(.25, .80, '(a) Presence labels', fontsize=10, weight='bold')
    fig.text(.51, .80, '(b) Target duration', fontsize=10, weight='bold')
    ax_labels = fig.add_axes([.25, .27, .20, .48])
    ax_duration = fig.add_axes([.51, .27, .46, .48])
    reference = fig.add_axes([.51, .845, .46, .04])
    reference.set(xlim=(0, 30), ylim=(0, 1), xticks=[], yticks=[])
    reference.barh(.45, 30, height=.7, color='#E9EEF1')
    maximum = max(float(d.max()) for d in groups.values())
    reference.barh(.45, maximum, height=.7, color=COLORS['val'])
    fig.text(.51, .90, f'Longest target: {maximum:.1f} s', fontsize=8.5, color='#298C8C')
    fig.text(.97, .90, '30 s', fontsize=8.5, color='#627782', ha='right')
    ax_labels.set(xlim=(0, 100), ylim=(-.55, 2.55), yticks=[], xticks=[0, 50, 100])
    ax_duration.set(xlim=(0, 6), ylim=(-.55, 2.55), yticks=[], xticks=range(7))
    max_fraction = max(float(empirical_profile(d)[1].max()) for d in groups.values())
    for task, center in zip(TASKS, [2., 1., 0.]):
        y_figure = .27 + .48 * (center + .55) / 3.1
        fig.text(.04, y_figure, NAMES[task], fontsize=9.7, weight='bold', va='center')
        ax_duration.axhline(center, color='#AFBDC5', lw=.6)
        for split, sign in [('train', 1), ('val', -1)]:
            summary = next(r for r in records if r['task'] == task and r['split'] == split)
            positive = len(groups[task, split])
            y = center + sign * .14
            ax_labels.barh(y, 100, height=.22, color='#EDF1F3')
            ax_labels.barh(y, 100 * positive / summary['recordings'], height=.22, color=COLORS[split])
            ax_labels.text(25, y, f"{positive}/{summary['recordings']}", ha='center', va='center', color='white', fontsize=9)
            edges, fraction = empirical_profile(groups[task, split])
            height = sign * .39 * fraction / max_fraction
            ax_duration.stairs(center + height, edges, baseline=center, fill=True,
                               alpha=.26, color=COLORS[split], lw=0)
            ax_duration.stairs(center + height, edges, color=COLORS[split], lw=1.0)
            median = float(np.median(groups[task, split]))
            index = min(np.searchsorted(edges, median, side='right') - 1, len(height) - 1)
            dot_y = center + height[index]
            ax_duration.plot([median, median], [center, dot_y], color=COLORS[split], lw=.8, ls=(0, (2, 2)))
            ax_duration.plot(median, dot_y, 'o', ms=3.1, color='white', markeredgecolor=COLORS[split], markeredgewidth=1)
            ax_duration.text(5.88, center + sign * .32, f'{median:.2f}s', fontsize=9.2,
                             color=COLORS[split], ha='right', va='center')
    for ax in [ax_labels, ax_duration]:
        ax.grid(axis='x', color='#E4EAED', lw=.65)
        ax.set_axisbelow(True)
        ax.tick_params(axis='x', length=0, labelsize=8.5, pad=5)
    ax_labels.set_xlabel('Positive recordings (%)', fontsize=9.1, labelpad=7)
    ax_duration.set_xlabel('Duration (s), enlarged', fontsize=9.1, labelpad=7)
    legend = [Line2D([0], [0], color=COLORS[s], lw=3, label=s.upper()) for s in ['train', 'val']]
    fig.legend(handles=legend, loc='lower center', bbox_to_anchor=(.41, .035), ncol=2,
               frameon=False, fontsize=8.5, handlelength=1.2, columnspacing=1.3)
    fig.text(.97, .055, 'Upper: TRAIN   Lower: VAL', fontsize=7.7, ha='right', color='#627782')
    save(fig, output, 'data_overview')
