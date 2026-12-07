import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "notebooks"))
from head_tracing import trace_from_heads


class HeadTracingTest(unittest.TestCase):
    def render(self, nodes, shafts, tips):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "arrows.png"
        canvas = Image.new("RGB", (255, 185), "white")
        draw = ImageDraw.Draw(canvas)
        for node in nodes:
            x0, y0, x1, y1 = node["box"]
            draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline="black")
        for shaft in shafts:
            draw.line(shaft, fill="black", width=1)
        boxes = []
        for x, y in tips:
            draw.polygon([(x, y), (x - 10, y - 4), (x - 10, y + 4)], fill="black")
            boxes.append([x - 10, y - 4, x + 1, y + 5])
        canvas.save(path)
        return path, boxes

    def test_keeps_physical_parallel_connectors_and_label_information_is_unused(self):
        nodes = [dict(id="A", box=[10, 35, 51, 91]), dict(id="B", box=[190, 35, 241, 91])]
        path, heads = self.render(nodes, [[(50, 50), (190, 50)], [(50, 78), (190, 78)]], [(190, 50), (190, 78)])
        outputs = trace_from_heads(path, nodes, heads)
        self.assertEqual([(r["source"], r["target"]) for r in outputs], [("A", "B"), ("A", "B")])
        self.assertNotEqual(outputs[0]["path"], outputs[1]["path"])
        self.assertEqual(trace_from_heads(path, [dict(n, label="removed") for n in nodes], heads), outputs)
        self.assertEqual(trace_from_heads(path, nodes, []), [])

    def test_shared_head_allows_two_sources(self):
        nodes = [dict(id="A", box=[15, 24, 56, 45]), dict(id="B", box=[15, 104, 56, 125]),
                 dict(id="C", box=[190, 60, 240, 90])]
        shafts = [[(55, 34), (94, 34), (94, 114), (55, 114)], [(94, 74), (190, 74)]]
        path, heads = self.render(nodes, shafts, [(190, 74)])
        outputs = trace_from_heads(path, nodes, heads)
        self.assertEqual({(r["source"], r["target"]) for r in outputs}, {("A", "C"), ("B", "C")})

    def test_continues_straight_at_crossing(self):
        nodes = [dict(id="left", box=[10, 70, 51, 91]), dict(id="right", box=[200, 70, 240, 91]),
                 dict(id="top", box=[115, 5, 146, 26]), dict(id="bottom", box=[115, 145, 146, 166])]
        path, heads = self.render(nodes, [[(50, 80), (200, 80)], [(130, 25), (130, 145)]], [(200, 80)])
        outputs = trace_from_heads(path, nodes, heads)
        self.assertEqual([(r["source"], r["target"]) for r in outputs], [("left", "right")])
        self.assertEqual(outputs[0]["path"][-1], (200, 80))

    def test_return_to_a_different_port_of_the_same_node(self):
        nodes = [dict(id="A", box=[190, 50, 230, 130])]
        shafts = [[(190, 110), (110, 110), (110, 73), (190, 73)]]
        path, heads = self.render(nodes, shafts, [(190, 73)])
        outputs = trace_from_heads(path, nodes, heads)
        self.assertEqual([(r["source"], r["target"]) for r in outputs], [("A", "A")])
