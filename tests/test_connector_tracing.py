import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "notebooks"))
from connector_tracing import trace_connectors


class ConnectorTracingTest(unittest.TestCase):
    def diagram(self, nodes, lines, heads, width=1):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        path = Path(temporary.name) / "image.png"
        image = Image.new("RGB", (260, 180), "white")
        draw = ImageDraw.Draw(image)
        for node in nodes:
            x0, y0, x1, y1 = node["box"]
            draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline="black")
        for line in lines:
            draw.line(line, fill="black", width=width)
        for head in heads:
            draw.polygon(head, fill="black")
        image.save(path)
        return path

    def test_shared_trunk_recovers_both_sources_from_a_single_visible_head(self):
        nodes = [dict(id="upper", box=[15, 24, 56, 45]),
                 dict(id="lower", box=[15, 104, 56, 125]),
                 dict(id="sink", box=[190, 60, 240, 90])]
        lines = [[(55, 34), (94, 34), (94, 114), (55, 114)], [(94, 74), (190, 74)]]
        head = [(190, 74), (174, 67), (174, 81)]
        for width in (1, 4):
            with self.subTest(width=width):
                recovered = trace_connectors(self.diagram(nodes, lines, [head], width), nodes)
                self.assertEqual(set(recovered), {("upper", "sink"), ("lower", "sink")})
                for path in recovered.values():
                    self.assertLess(path[0][0], 65)
                    self.assertGreater(path[-1][0], 180)

        self.assertEqual(trace_connectors(self.diagram(nodes, lines, []), nodes), {})

    def test_fork_turns_toward_source_when_straight_arm_ends_at_other_head(self):
        nodes = [dict(id="source", box=[10, 67, 50, 82]),
                 dict(id="upper", box=[195, 28, 245, 41]),
                 dict(id="lower", box=[195, 106, 245, 121])]
        lines = [[(49, 74), (101, 74)], [(195, 34), (101, 34), (101, 114), (195, 114)]]
        heads = [[(195, y), (181, y - 6), (181, y + 6)] for y in (34, 114)]
        recovered = trace_connectors(self.diagram(nodes, lines, heads), nodes)
        self.assertEqual(set(recovered), {("source", "upper"), ("source", "lower")})

    def test_turn_in_dashed_shaft(self):
        nodes = [dict(id="left", box=[10, 105, 45, 127]), dict(id="right", box=[200, 35, 240, 56])]
        # Consecutive dash runs agree on an unseen elbow at (130, 115).
        lines = [[(x, 115), (x + 5, 115)] for x in range(49, 120, 10)]
        lines += [[(130, y), (130, min(115, y + 5))] for y in range(45, 113, 10)]
        lines += [[(x, 45), (x + 5, 45)] for x in range(130, 199, 10)]
        heads = [[(200, 45), (186, 39), (186, 51)]]
        recovered = trace_connectors(self.diagram(nodes, lines, heads), nodes)
        self.assertEqual(set(recovered), {("left", "right")})
        path = recovered["left", "right"]
        self.assertTrue(any(abs(x - 130) <= 2 and abs(y - 115) <= 2 for x, y in path))

    def test_crossing_respects_direction_and_dashes(self):
        nodes = [dict(id="east", box=[205, 70, 245, 91]),
                 dict(id="west", box=[10, 70, 50, 91]),
                 dict(id="north", box=[115, 5, 146, 26]),
                 dict(id="south", box=[115, 145, 146, 166])]
        lines = [[(x, 80), (min(205, x + 8), 80)] for x in range(49, 206, 13)]
        lines.append([(130, 25), (130, 145)])
        heads = [[(49, 80), (60, 75), (60, 85)], [(130, 145), (125, 134), (135, 134)]]
        recovered = trace_connectors(self.diagram(nodes, lines, heads), nodes)
        self.assertEqual(set(recovered), {("east", "west"), ("north", "south")})
