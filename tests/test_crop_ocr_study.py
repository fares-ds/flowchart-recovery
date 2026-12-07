from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'notebooks'))
from crop_ocr_study import change, evaluate_labels, paired_summary, reference_graph
from screenshot_study import score


class CropOCRStudyTests(unittest.TestCase):
    def setUp(self):
        self.triples = [('Start', 'connectedTo', 'Check'), ('Check', 'yes', 'Ship')]
        self.gold = reference_graph(self.triples)
        self.nodes = [{'id': n} for n in ('p', 'q', 'r', 'd')]
        self.edges = [('p', 'q'), ('q', 'r'), ('d', 'p')]

    def test_identical_frozen_edges_gain_two_connections_from_one_label(self):
        labels = dict(p='Start', q='Chec', r='Ship', d='duplicate')
        before = evaluate_labels(self.nodes, self.edges, labels, self.gold)
        labels['q'] = ' CHECK\n'
        after = evaluate_labels(self.nodes, self.edges, labels, self.gold)
        self.assertEqual((before['reachable'], after['reachable']), (0, 2))
        self.assertEqual(after['edge']['hits'], 2)
        self.assertEqual(after['edge']['predicted'], before['edge']['predicted'])
        self.assertEqual(change(before['correct_edges'], after['correct_edges'])['gained'],
                         [('check', 'ship'), ('start', 'check')])

    def test_duplicate_labels_count_once_and_unused_endpoint_can_be_reachable(self):
        labels = dict(p='start', q='check', r='', d='CHECK')
        edges = [('p', 'd'), ('d', 'p')]
        evaluated = evaluate_labels(self.nodes, edges, labels, self.gold)
        self.assertEqual((evaluated['reachable'], evaluated['edge']['hits']), (1, 0))
        old = score(dict(nodes=[dict(id=i, label=t) for i,t in labels.items()],
                         edges=[dict(source=a, target=b) for a,b in edges]), self.triples)
        self.assertEqual(evaluated['edge'], old['edge'])
        self.assertEqual(evaluated['node'], old['node'])
        self.assertEqual(evaluated['unreadable_nodes'], 1)
        with self.assertRaises(ValueError):
            evaluate_labels(self.nodes, edges, {'p': 'start'}, self.gold)

    def test_paired_uncertainty_preserves_whole_diagrams(self):
        def outcome(f1):
            return dict(edge=dict(f1=f1, hits=1), node=dict(f1=f1), reachable=1)
        diagrams = [dict(renderer=r, tesseract=outcome(0), glm=outcome(1)) for r in ('a','b','b')]
        summary = paired_summary(diagrams)
        self.assertEqual(summary['edge_f1']['interval_95'], [1, 1])
        self.assertEqual(summary['correct_edges']['mean'], 0)
