import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'notebooks'))
import generated_arrow_study as study


class GeneratedArrowStudyTest(unittest.TestCase):
    def setUp(self):
        self.gold = [dict(id='B', box=[24, 0, 32, 8]), dict(id='A', box=[0, 0, 8, 8])]
        self.inputs = study._anonymous(self.gold)
        self.line = [[8, 4], [24, 4]]
        self.refs = [dict(source='A', target='B', path=self.line, stroke_width=2, changed=True)]

    def test_anonymous_boxes_remove_renderer_metadata_and_order(self):
        decorated = [dict(n, id='ignored', label='instruction', rank=i) for i, n in enumerate(reversed(self.gold))]
        self.assertEqual(self.inputs, study._anonymous(decorated))
        self.assertEqual([set(n) for n in self.inputs], [{'id', 'box'}] * 2)

    def test_duplicate_and_unmatched_detections_count_as_errors(self):
        inputs = self.inputs + [dict(id='duplicate', box=[1, 0, 9, 8]), dict(id='A', box=[0, 16, 8, 24])]
        pred = {('n1', 'n2'): self.line, ('duplicate', 'n2'): self.line, ('A', 'n2'): self.line}
        result = study.score(pred, inputs, self.gold, self.refs)
        self.assertEqual(result['node']['hits'], 2)
        self.assertEqual(result['node']['predicted'], 4)
        self.assertEqual(result['edge']['hits'], 1)
        self.assertEqual(result['edge']['unmapped'], 2)
        self.assertEqual(result['edge']['precision'], 1 / 3)
        self.assertEqual(result['focal'], dict(hits=1, reference=1))

    def test_reversed_route_keeps_geometric_credit_only(self):
        reverse = {('n2', 'n1'): self.line[::-1]}
        result = study.score(reverse, self.inputs, self.gold, self.refs)
        self.assertEqual(result['path']['tolerance'][1]['f1'], 1.)
        self.assertEqual(result['edge']['f1'], 0.)
        self.assertEqual(result['edge']['reversed'], 1)
        self.assertEqual(result['focal']['hits'], 0)

    def test_paired_effects_preserve_images_including_empty_predictions(self):
        rows = []
        for method, variant, prediction in [
            ('baseline', 'control', {('n1', 'n2'): self.line}),
            ('baseline', 'treatment', {}),
            ('candidate', 'control', {('n1', 'n2'): self.line}),
            ('candidate', 'treatment', {('n1', 'n2'): self.line}),
        ]:
            scores = study.score(prediction, self.inputs, self.gold, self.refs)
            rows.append(dict(method=method, factor='dashed', boxes='automatic', pair_id='layout',
                             variant=variant, **scores))
        groups = study._group_summary(rows)
        baseline = next(r for r in groups if r['method'] == 'baseline' and r['factor'] == 'all')
        self.assertEqual(baseline['diagrams'], 2)
        self.assertEqual(baseline['edge']['f1'], .5)
        self.assertEqual(baseline['focal'], dict(hits=1, reference=2))
        self.assertEqual(study._paired(rows)[0]['treatment_minus_control'], -1.)
        self.assertEqual(study._method_deltas(rows)[0]['candidate_minus_baseline'], .5)
        with self.assertRaisesRegex(ValueError, 'Incomplete pair'):
            study._paired(rows[:-1])


if __name__ == '__main__':
    unittest.main()
