"""Check the plotted population and empirical probability normalization."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import summarize
from duration_plot import empirical_profile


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

    def test_bins_include_all_observations_without_float_boundary_artifacts(self):
        values = np.array([.2, .6, .6 + 1e-15, 1.2, 5.1])
        edges, fraction = empirical_profile(values)
        self.assertEqual((float(edges[0]), float(edges[-1])), (0., 6.))
        self.assertAlmostEqual(float(fraction.sum()), 1.)
        self.assertAlmostEqual(float(fraction[3]), .4)


if __name__ == '__main__':
    unittest.main()
