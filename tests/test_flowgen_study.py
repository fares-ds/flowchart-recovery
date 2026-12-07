import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "notebooks"))
import flowgen_study as study


class FlowGenStudyTest(unittest.TestCase):
    def test_containment_and_quoted_label(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "example.txt"
            path.write_text('<"Plan, review", connectedTo, Release>\n'
                            '<Release, approved by, Sales>\n'
                            '<Sales, approved by, Planning, Design, and Delivery>\n'
                            '<Plan, partOf, Sprint>\n<Sprint, partOf, Quarter>\n')
            labels, edges, groups = study.graph_reference(study.read_triples(path))
        self.assertEqual(labels, {"Plan, review", "Release", "Plan", "Sales", "Planning, Design, and Delivery"})
        self.assertEqual(edges, [("Plan, review", "", "Release"), ("Release", "approved by", "Sales"),
                                 ("Sales", "approved by", "Planning, Design, and Delivery")])
        self.assertEqual(groups, {"Sprint", "Quarter"})

    def test_bad_containment_does_not_invalidate_arrows(self):
        row = study.describe(dict(id="x", renderer="graphviz", difficulty="hard"), {
            "width": 100, "height": 200,
            "triples": [("Plan", "partOf", "Plan"), ("Plan", "connectedTo", "Release")],
        })
        self.assertEqual((row["nodes"], row["arrows"], row["groups"]), (2, 1, None))

    def test_execution_failures_and_missing_predictions(self):
        rows = [dict(renderer="mermaid", difficulty="easy", status="ok", f1=1),
                dict(renderer="mermaid", difficulty="easy", status="error")]
        result = study.aggregate(rows, ("f1",))[0]
        self.assertEqual((result["failed"], result["f1"]), (1, 0.5))
        rows.append(dict(renderer="mermaid", difficulty="easy", status="pending"))
        self.assertIsNone(study.aggregate(rows, ("f1",))[0]["f1"])

    def test_paired_difference_uses_every_heldout_diagram(self):
        rows = [
            dict(renderer="mermaid", difficulty="easy", scores={"glm": .9, "ppocr": .8}),
            dict(renderer="graphviz", difficulty="hard", scores={"glm": .4, "ppocr": .3}),
        ]
        self.assertIsNone(study.paired_interval(rows, 3)["delta"])
        result = study.paired_interval(rows, 2)
        for key in ("delta", "lower", "upper"):
            self.assertAlmostEqual(result[key], .1)

    def test_eight_worked_examples_reproduce_original_counts(self):
        dev = study.ROOT / "data" / "flowgen-dev"
        samples = json.loads((dev / "manifest.json").read_text())["samples"]
        tesseract = json.loads((study.RESULTS.parent / "tesseract.json").read_text())
        glm = json.loads((study.RESULTS.parent / "glm.json").read_text())
        hits = nodes = arrows = arrow_hits = glm_hits = glm_items = 0
        for sample in samples:
            labels, edges, _ = study.graph_reference(study.read_triples(dev / sample["triples"]))
            items = tesseract[sample["image"]]
            expected = study.graph_features(labels, edges)
            actual = study.graph_features(items, [(a, "", b) for a, b in zip(items, items[1:])])
            nodes += expected[0].total()
            hits += (expected[0] & actual[0]).total()
            arrows += expected[1].total()
            arrow_hits += (expected[1] & actual[1]).total()
            text = [line for line in glm[sample["image"]] if line.strip()]
            glm_hits += round(study.ocr_scores(labels, text)["recall"] * len(labels))
            glm_items += len(text)
        self.assertEqual((hits, nodes, arrow_hits, arrows), (43, 79, 5, 83))
        self.assertEqual((glm_hits, glm_items), (73, 114))


if __name__ == "__main__":
    unittest.main()
