import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'notebooks'))
import fork_node_study as study


class ForkComparisonTest(unittest.TestCase):
    def test_matched_controls_and_treatments_stay_together_in_intervals(self):
        rows = []
        for feature in ('fork', 'merge'):
            for pair in range(3):
                for variant in ('control', 'treatment'):
                    old, new = (.5, 1.) if variant == 'control' else (.5, 0.)
                    for method, value in [('baseline', old), ('candidate', new)]:
                        rows.append(dict(factor=feature, pair_id=f'{feature}-{pair}',
                                         id=f'{feature}-{pair}-{variant}', method=method,
                                         edge=dict(f1=value), node=dict(f1=value)))
        overall = next(g for g in study.differences(rows) if g['factor'] == 'all')
        self.assertEqual((overall['diagrams'], overall['layouts']), (12, 6))
        self.assertEqual(overall['edge']['interval'], [0., 0.])
        with self.assertRaisesRegex(ValueError, 'Incomplete detector'):
            study.differences(rows[1:])

    def test_partial_pairs_use_diagram_weighted_mean(self):
        stats = study.paired_intervals([[[(1., .5)], [(0., 0.), (0., 0.)]]])
        self.assertAlmostEqual(stats['node']['delta'], 1/3)
        self.assertAlmostEqual(stats['edge']['delta'], 1/6)
