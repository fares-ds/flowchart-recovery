import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'notebooks'))
from screenshot_geometry import detect_geometry


class ScreenshotGeometryTest(unittest.TestCase):
    def test_rectangle_and_diamond_on_transparent_canvas(self):
        img = Image.new('RGBA', (300, 130))
        draw = ImageDraw.Draw(img)
        draw.rectangle((10, 35, 90, 90), outline='black', width=2)
        draw.polygon([(147, 62), (204, 18), (261, 62), (204, 106)], fill='#fff2af', outline='black')
        draw.text((27, 55), 'Start', fill='black')
        draw.text((183, 55), 'Check', fill='black')
        draw.line((91, 62, 146, 62), fill='black', width=2)
        draw.polygon([(135,56),(146,62),(135,68)], fill='black')
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'unseen.png'
            img.save(path)
            nodes = detect_geometry(path)['nodes']
        self.assertEqual(len(nodes), 2)
        boxes = {n['kind']: n['box'] for n in nodes}
        for kind, expected in [('process', (10,35,91,91)), ('decision', (147,18,262,107))]:
            self.assertTrue(all(abs(a-b) <= 4 for a,b in zip(boxes[kind], expected)), boxes)

    def test_blank_canvas_does_not_become_a_node(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'alone.png'
            Image.new('RGB', (51,45), 'black').save(path)
            self.assertEqual(detect_geometry(path)['nodes'], [])
