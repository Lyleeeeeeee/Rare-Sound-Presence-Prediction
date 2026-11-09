"""Check the plotted population and empirical probability normalization."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import summarize
import duration_plot


class DurationPlotTests(unittest.TestCase):
    def test_distribution_uses_positive_trainval_mixtures_only(self):
        records = []
        for task in ['glassbreak', 'gunshot', 'babycry']:
            for split in ['train', 'val']:
                records.append(dict(file=f'{task}_{split}_positive', task=task,
                                    split=split, label=1, event_duration=.7, ebr=0))
                records.append(dict(file=f'{task}_{split}_negative', task=task,
                                    split=split, label=0, event_duration=None, ebr=None))
            records.append(dict(file=f'{task}_test', task=task, split='test',
                                label=1, event_duration=29., ebr=0))
        rows, durations = summarize(records)
        self.assertEqual(sum(r['recordings'] for r in rows), 12)
        self.assertEqual(sum(r['positive'] for r in rows), 6)
        for group in durations:
            np.testing.assert_array_equal(group, [.7])

    def test_pooled_display_retains_both_splits_within_each_class(self):
        self.assertTrue(hasattr(duration_plot, 'pool_duration_groups'),
                        'The simplified display needs an explicit pooling function')
        groups = {}
        for i, task in enumerate(['glassbreak', 'gunshot', 'babycry']):
            groups[task, 'train'] = np.array([.5 + i, 1. + i])
            groups[task, 'val'] = np.array([1.5 + i])
        pooled = duration_plot.pool_duration_groups(groups)
        for i, task in enumerate(['glassbreak', 'gunshot', 'babycry']):
            np.testing.assert_array_equal(pooled[task], [.5 + i, 1. + i, 1.5 + i])


if __name__ == '__main__':
    unittest.main()
