import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "notebooks"))
from arrow_pilot import edge_errors, edge_score, reading_order


class ArrowPilotTest(unittest.TestCase):
    def test_reversed_arrow_costs_a_false_positive_and_a_false_negative(self):
        gold = {("a", "b"), ("b", "c")}
        pred = {("b", "a"), ("b", "c")}
        self.assertEqual(edge_score(gold, pred)["f1"], 0.5)
        errors = edge_errors(gold, pred)
        self.assertEqual(errors["reversed"], {("b", "a")})
        self.assertFalse(errors["missed"] or errors["extra"])

    def test_bidirectional_reference_keeps_both_arrows(self):
        gold, pred = {("a", "b"), ("b", "a")}, {("b", "a")}
        self.assertEqual(edge_score(gold, pred)["recall"], 0.5)
        errors = edge_errors(gold, pred)
        self.assertFalse(errors["reversed"])
        self.assertEqual(errors["missed"], {("a", "b")})

    def test_duplicate_endpoints_and_abstention(self):
        repeated = [("a", "b"), ("a", "b")]
        self.assertEqual(edge_score(repeated, repeated)["hits"], 1)
        self.assertEqual(edge_score(repeated, set()),
                         dict(actual=1, predicted=0, hits=0, precision=0, recall=0, f1=0))
        self.assertEqual(edge_errors(repeated, [])["missed"], {("a", "b")})

    def test_reading_order_sorts_boxes_before_chaining(self):
        nodes = [{"id": "c", "box": [0, 12, 8, 18]}, {"id": "b", "box": [12, 0, 18, 8]},
                 {"id": "a", "box": [0, 0, 8, 8]}]
        self.assertEqual(set(reading_order(nodes)), {("a", "b"), ("b", "c")})
