import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "notebooks"))
import screenshot_study as study


def graph(labels, edges):
    return dict(nodes=[dict(id=f"n{i}", label=label) for i, label in enumerate(labels)],
                edges=[dict(source=f"n{a}", target=f"n{b}") for a, b in edges])


class ScreenshotStudyTest(unittest.TestCase):
    def test_arbitrary_ids_normalize_text_and_ignore_arrow_captions_and_containment(self):
        ref = [("Plan today", "connectedTo", "Go"), ("Plan today", "Yes", "Go"), ("Go", "partOf", "Group")]
        pred = graph(["GO", " Plan\nToday "], [(1, 0), (1, 0)])
        result = study.score(pred, ref)
        self.assertTrue(result["exact"])
        self.assertEqual(result["node"]["reference"], 2)
        self.assertEqual(result["edge"]["reference"], 1)

    def test_ocr_errors_and_reversed_arrows_lose_edge_credit(self):
        ref = [("Plan", "connectedTo", "Review")]
        for pred in (graph(["Plan", "Review"], [(1, 0)]), graph(["Plan", "Rev1ew"], [(0, 1)])):
            result = study.score(pred, ref)
            self.assertEqual((result["edge"]["hits"], result["edge"]["predicted"]), (0, 1))
            self.assertFalse(result["exact"])

    def test_extra_blank_and_duplicate_nodes_count_as_predictions(self):
        ref = [("A", "connectedTo", "B")]
        result = study.score(graph(["A", "B", "A", ""], [(0, 1), (2, 1), (3, 0)]), ref)
        self.assertEqual((result["node"]["hits"], result["node"]["predicted"]), (2, 4))
        self.assertEqual((result["edge"]["hits"], result["edge"]["predicted"]), (1, 3))
        self.assertEqual(result["unreadable_nodes"], 1)
        duplicate_only = study.score(graph(["A", "A", "B"], [(1, 2)]), ref)
        self.assertEqual(duplicate_only["edge"]["hits"], 0)

    def test_empty_output_stays_in_renderer_and_macro_denominators(self):
        ref = [("A", "connectedTo", "B")]
        base = dict(split="pilot", method="geometry", renderer="graphviz")
        rows = [dict(base, **study.score(graph(["A", "B"], [(0, 1)]), ref)),
                dict(base, **study.score(graph([], []), ref))]
        overall = study.summarize(rows)[0]
        self.assertEqual(overall["edge"]["f1"], .5)
        self.assertEqual(overall["edge"]["reference"], 2)
        self.assertEqual(overall["edge"]["precision"], .5)
        self.assertEqual(overall["diagrams"], 2)

    def test_orphan_edge_rejected(self):
        with self.assertRaisesRegex(ValueError, "missing endpoint"):
            study.score(graph(["Plan"], [(0, 1)]), [("Plan", "connectedTo", "Act")])
