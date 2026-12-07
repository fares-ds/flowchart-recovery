from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'notebooks'))
from connector_tracing import trace_connectors
from fork_geometry import detect_fork_geometry
from screenshot_geometry import detect_geometry


class ForkGeometryTest(unittest.TestCase):
    def test_rejects_empty_space_in_a_fork_but_keeps_the_blank_destination(self):
        image = Image.new('RGB', (390, 245), 'white')
        draw = ImageDraw.Draw(image)
        for line in [[(70,115),(165,115),(165,49),(303,49)],
                     [(165,115),(165,186),(303,186)], [(333,170),(333,67)]]:
            draw.line(line, fill='black', width=2)
        for head in [[(303,49),(291,44),(291,54)], [(303,186),(291,181),(291,191)],
                     [(333,67),(327,78),(339,78)]]:
            draw.polygon(head, fill='black')
        for box, label in [((12,97,70,133), 'A'), ((303,32,363,67), 'B'), ((303,170,363,202), '')]:
            draw.rectangle(box, fill='white', outline='black', width=2)
            draw.text((box[0]+16, box[1]+10), label, fill='black')
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'fork.png'
            image.save(path)
            original = detect_geometry(path)['nodes']
            nodes = detect_fork_geometry(path)['nodes']
            self.assertEqual(len(original), 4)
            self.assertEqual(len(nodes), 3)
            self.assertTrue(all(n in original for n in nodes))
            top, left, bottom = [n['id'] for n in nodes]
            self.assertEqual(set(trace_connectors(path, nodes)), {(left, top), (left, bottom), (bottom, top)})

    def test_corner_touching_blank_nodes_survive(self):
        image = Image.new('RGBA', (240, 130), (0,0,0,0))
        draw = ImageDraw.Draw(image)
        for box in [(12,12,72,47), (72,47,132,82), (132,82,192,117)]:
            draw.rectangle(box, fill='white', outline='black', width=2)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'neighbors.png'
            image.save(path)
            original = detect_geometry(path)
            self.assertEqual(len(original['nodes']), 3)
            self.assertEqual(detect_fork_geometry(path), original)

    def test_four_blank_nodes_in_a_directed_cycle_survive(self):
        image = Image.new('RGB', (350, 240), 'white')
        draw = ImageDraw.Draw(image)
        for line in [[(76,50),(247,50)], [(280,67),(280,160)], [(247,182),(76,182)], [(43,160),(43,67)]]:
            draw.line(line, fill='black', width=2)
        for head in [[(247,50),(235,45),(235,55)], [(280,160),(275,148),(285,148)],
                     [(76,182),(88,177),(88,187)], [(43,67),(38,79),(48,79)]]:
            draw.polygon(head, fill='black')
        for box in [(12,30,76,67), (247,30,313,67), (12,160,76,203), (247,160,313,203)]:
            draw.rectangle(box, fill='white', outline='black', width=2)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'cycle.png'
            image.save(path)
            nodes = detect_fork_geometry(path)['nodes']
            self.assertEqual(len(nodes), 4)
            nw, ne, sw, se = [n['id'] for n in nodes]
            self.assertEqual(set(trace_connectors(path, nodes)), {(nw, ne), (ne, se), (se, sw), (sw, nw)})

    def test_intact_border_or_central_label_can_support_a_node(self):
        # Supplied boxes mimic overlapping candidates from the shape detector.
        # One picture contains the complete border. The other has an occluded
        # border but its centered label still identifies a node.
        boxes = [[50,45,190,140], [20,25,80,65], [160,25,220,65]]
        original = dict(nodes=[dict(id=f'n{i}', box=b, kind='process') for i, b in enumerate(boxes)], heads=[])
        with TemporaryDirectory() as tmp, patch('fork_geometry.detect_geometry', return_value=original):
            path = Path(tmp) / 'overlapping.png'
            for intact in (True, False):
                image = Image.new('RGB', (245,165), 'white')
                draw = ImageDraw.Draw(image)
                order = (1,2,0) if intact else (0,1,2)
                for i in order:
                    x, y, u, v = boxes[i]
                    draw.rectangle((x,y,u-1,v-1), fill='white', outline='black', width=2)
                if not intact:
                    draw.text((100,80), 'Stage', fill='black')
                image.save(path)
                with self.subTest(intact=intact):
                    self.assertEqual(detect_fork_geometry(path), original)
