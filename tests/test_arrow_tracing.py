import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "notebooks"))
from arrow_tracing import trace_arrows


class ArrowTracingTest(unittest.TestCase):
    def test_pixel_direction_and_abstention(self):
        nodes = [{"id": "left", "box": [10, 35, 61, 91]}, {"id": "right", "box": [190, 35, 241, 91]}]
        forward, backward = ("left", "right"), ("right", "left")
        cases = [("filled", False, forward), ("filled", False, backward),
                 ("open", False, forward), ("filled", True, forward), ("none", False, None)]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "connector.png"
            for head, dashed, expected in cases:
                with self.subTest(head=head, dashed=dashed, expected=expected):
                    image = Image.new("RGB", (250, 125), "white")
                    draw = ImageDraw.Draw(image)
                    for node in nodes:
                        left, top, right, bottom = node["box"]
                        draw.rectangle((left, top, right - 1, bottom - 1), outline="black")
                    if dashed:
                        for x in range(60, 185, 12):
                            draw.line((x, 62, min(189, x + 6), 62), fill="black", width=2)
                    else:
                        draw.line((60, 62, 190, 62), fill="black", width=2)
                    if head == "filled":
                        tip, base = (60, 75) if expected == backward else (190, 175)
                        draw.polygon([(tip, 62), (base, 56), (base, 68)], fill="black")
                    elif head == "open":
                        draw.line([(180, 57), (190, 62), (180, 67)], fill="black", width=2)
                    image.save(path)
                    predictions = trace_arrows(path, nodes)
                    self.assertEqual(set(predictions), {expected} if expected else set())
                    if expected:
                        traced = predictions[expected]
                        self.assertEqual(traced[0][0] < traced[-1][0], expected == forward)
