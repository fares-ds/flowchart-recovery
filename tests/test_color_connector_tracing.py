from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'notebooks'))
from color_connector_tracing import _choose_turn, _consistent_gaps, compare_tracers, trace_color_connectors
from fork_geometry import detect_fork_geometry
from head_tracing import _distance


class ColorConnectorTest(unittest.TestCase):
    def test_original_screenshot_preserves_existing_routes_and_traces_nine_arrows(self):
        path = ROOT / 'data/flowgen-dev/graphviz_361.png'
        nodes = detect_fork_geometry(path)['nodes']
        boxes = {node['id']: node['box'] for node in nodes}
        runs = compare_tracers(path, nodes)
        # The reference contains a seven-edge chain and two long side routes.
        expected = {(f'n{i}', f'n{i + 1}') for i in range(1, 8)} | {('n1', 'n6'), ('n2', 'n7')}
        self.assertEqual(len(runs['baseline']), 3)
        for mode in ('color', 'strict'):
            self.assertEqual(set(runs[mode]), expected)
            for pair, line in runs['baseline'].items():
                self.assertEqual(runs[mode][pair], line)
            for (source, target), line in runs[mode].items():
                self.assertLessEqual(_distance(line[0], boxes[source]), 8)
                self.assertLessEqual(_distance(line[-1], boxes[target]), 8)
            # Both side routes bend outside the central column.
            self.assertGreater(max(x for x, _ in runs[mode]['n1', 'n6']), 570)
            self.assertLess(min(x for x, _ in runs[mode]['n2', 'n7']), 200)
        self.assertEqual(trace_color_connectors(path, nodes, runs['baseline']), runs['strict'])

    def test_crossing_continues_straight_and_equal_fork_abstains(self):
        incoming = [(x, 0) for x in range(-10, 1)]
        straight = [(x, 0) for x in range(11)]
        up = [(i, i) for i in range(11)]
        down = [(i, -i) for i in range(11)]
        self.assertEqual(_choose_turn(incoming, [up, down]), [])
        self.assertEqual(_choose_turn(incoming, [straight, up]), [straight])

    def test_gap_must_fit_the_other_gaps_and_align_with_both_strokes(self):
        points = np.column_stack([np.arange(55), np.zeros(55)])
        ink = np.ones(len(points), bool)
        for start in (8, 21, 34):
            ink[start:start + 5] = False
        self.assertTrue(_consistent_gaps(points, ink, 17))
        uneven = ink.copy()
        uneven[21:33] = False
        self.assertFalse(_consistent_gaps(points, uneven, 17))
        turn = points.copy()
        turn[26:34] = [(26, y) for y in range(8)]
        self.assertFalse(_consistent_gaps(turn, ink, 17))

    def test_no_nodes_preserves_empty_baseline(self):
        runs = compare_tracers(None, [], baseline={})
        self.assertEqual(runs, {'baseline': {}, 'color': {}, 'strict': {}})


if __name__ == '__main__':
    unittest.main()
