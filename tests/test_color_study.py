"""Keep deployment decisions tied to endpoint precision and actual route geometry."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'notebooks'))
from color_connector_study import edge_counts
from color_route_decision import promotion_criteria


class ColorStudyTest(unittest.TestCase):
    def test_extra_and_reversed_with_duplicate_ocr(self):
        nodes = [dict(id=k) for k in ('a', 'b', 'c')]
        labels = dict(a='Left', b='Right', c='Right')
        reference = dict(labels=['left', 'right'], edges=[('left', 'right')])
        edges = [dict(source='b', target='a'), dict(source='c', target='a')]
        scores = edge_counts(nodes, edges, labels, reference)
        self.assertEqual((scores['hits'], scores['missed'], scores['reversed'], scores['extra']), (0, 1, 1, 2))

    def test_strict_improvement_cannot_override_a_failed_safeguard(self):
        old = dict(hits=20, precision=.8, mean_f1=.4)
        new = dict(hits=25, precision=.8, mean_f1=.45)
        case = dict(hits=9, predicted=9, reference=9)
        paths = dict(baseline=.8, strict=.8)
        def evaluate():
            return promotion_criteria(dict(baseline=old, strict=new), paths, case)
        self.assertTrue(all(evaluate().values()))
        new['precision'] = .79
        paths['strict'] = .79
        self.assertEqual({k for k, v in evaluate().items() if not v},
                         {'precision_maintained', 'generated_path_maintained'})
