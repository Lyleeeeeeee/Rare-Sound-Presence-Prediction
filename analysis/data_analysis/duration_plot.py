"""One compact class-duration figure, pooled over positive TRAIN/VAL mixtures."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

TASKS = ['glassbreak', 'gunshot', 'babycry']
NAMES = ['Glass breaking', 'Gunshot', 'Baby crying']
COLORS = ['#355C75', '#2D918B', '#C58B58']


def pool_duration_groups(groups):
    """Pool only the two explicitly selected split arrays within each class."""
    return {task: np.concatenate([groups[task, 'train'], groups[task, 'val']])
            for task in TASKS}


def plot_profiles(groups, output):
    """Show three bounded violin densities and exact median durations."""
    pooled = pool_duration_groups(groups)
    values = [pooled[task] for task in TASKS]
    for durations in values:
        if not len(durations) or not np.isfinite(durations).all() or (durations <= 0).any():
            raise ValueError('Expected positive finite durations')
        if durations.max() > 6:
            raise ValueError('The display range must contain every duration')
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'pdf.fonttype': 42, 'text.color': '#203B4A',
                         'axes.labelcolor': '#203B4A'})
    fig = plt.figure(figsize=(6.3, 3.3), facecolor='white')
    ax = fig.add_axes([.24, .22, .72, .44])
    positions = np.array([3., 2., 1.])
    violins = ax.violinplot(values, positions=positions, orientation='horizontal',
                           widths=.70, showextrema=False, showmeans=False,
                           showmedians=False, points=200, bw_method='scott')
    for body, color, durations in zip(violins['bodies'], COLORS, values):
        body.set_facecolor(color)
        body.set_edgecolor(color)
        body.set_linewidth(.9)
        body.set_alpha(.72)
        # Matplotlib evaluates the KDE only between the observed minimum/maximum.
        bounds = body.get_paths()[0].vertices[:, 0]
        np.testing.assert_allclose([bounds.min(), bounds.max()],
                                   [durations.min(), durations.max()], rtol=0, atol=1e-12)
    medians = [float(np.median(durations)) for durations in values]
    ax.scatter(medians, positions, s=25, facecolor='white', edgecolor='#2B4655',
               linewidth=.7, zorder=4)
    ax.set(xlim=(0, 6), ylim=(.45, 3.55), xticks=range(7),
           yticks=positions, yticklabels=NAMES)
    ax.set_xlabel('Target duration (s)', fontsize=10.5, labelpad=6)
    ax.tick_params(axis='x', labelsize=9, length=3, color='#B7C6CD')
    ax.tick_params(axis='y', labelsize=10.5, length=0, pad=10)
    ax.grid(axis='x', color='#E6ECEF', linewidth=.7)
    ax.set_axisbelow(True)
    for name in ['left', 'right', 'top']:
        ax.spines[name].set_visible(False)
    ax.spines['bottom'].set_color('#B7C6CD')
    ax.spines['bottom'].set_linewidth(.7)
    percentage = ax.secondary_xaxis('top', functions=(lambda s: 100*s/30,
                                                     lambda p: 30*p/100))
    percentage.set_xticks([0, 5, 10, 15, 20], ['0%', '5%', '10%', '15%', '20%'])
    percentage.set_xlabel('Share of a 30-second recording', fontsize=9.5, labelpad=7)
    percentage.tick_params(axis='x', labelsize=9, length=0, pad=4, colors='#687F8A')
    percentage.spines['top'].set_visible(False)
    fig.text(.04, .93, 'Target sound duration', fontsize=12.8, weight='bold')
    fig.text(.04, .86, 'Positive mixtures · TRAIN + VAL pooled', fontsize=9.3, color='#687F8A')
    fig.text(.96, .025, 'White dots: medians', ha='right', fontsize=8.2, color='#687F8A')
    for name in ['target_duration', 'data_overview']:
        for extension in ['png', 'pdf']:
            fig.savefig(output / f'{name}.{extension}', dpi=220, facecolor='white')
    plt.close(fig)
