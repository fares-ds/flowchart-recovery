import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'notebooks'))
from screenshot_recovery import export, recover, to_mermaid


class ScreenshotRecoveryTest(unittest.TestCase):
    def test_text_is_literal_and_equal_labels_keep_two_nodes(self):
        text = 'Check "end" <br/> ] %% #quot; `x` &'
        graph = dict(nodes=[dict(id='unsafe [end]', kind='decision', label=text),
                            dict(id='B', kind='process', label=text),
                            dict(id='C', kind='terminator', label='')],
                     edges=[dict(source='unsafe [end]', target='B')])
        mmd = to_mermaid(graph)
        self.assertIn('n1{"Check #34;end#34; #60;br/#62; #93; #37;#37; #35;quot; #96;x#96; #38;"}', mmd)
        self.assertIn('n2["Check ', mmd)
        self.assertIn('n3(["n3"])', mmd)
        self.assertIn('n1 --> n2', mmd)
        self.assertNotIn('unsafe', mmd)

    @unittest.skipUnless(shutil.which('tesseract'), 'Tesseract 5 is required for live OCR')
    def test_raw_ocr_route_and_files_keep_blank_label(self):
        boxes = [[10,25,120,85], [265,25,375,85], [140,96,220,142]]
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'outside-study.png'
            image = Image.new('RGBA', (390,155), (255,255,255,0))
            draw = ImageDraw.Draw(image)
            for left, top, right, bottom in boxes:
                draw.rectangle((left,top,right-1,bottom-1), outline='black', width=2)
            for x in (65,320):
                draw.text((x,54), 'Test', fill='black', font_size=23, anchor='mm')
            draw.line((119,55,265,55), fill='black', width=2)
            draw.polygon([(265,55),(250,49),(250,61)], fill='black')
            image.save(path)
            detections = dict(nodes=[dict(id=f'n{i+1}', box=b, kind='process') for i,b in enumerate(boxes)],
                              heads=[[250,49,266,62]])
            for detector in ('geometry','yolo'):
                with self.subTest(detector=detector):
                    graph = recover(path, detections=detections, detector=detector)
                    self.assertEqual([n['label'] for n in graph['nodes']], ['Test','Test',''])
                    self.assertEqual([(e['source'],e['target']) for e in graph['edges']], [('n1','n2')])
                    json_path, mermaid_path = export(graph, Path(folder) / 'out', path.stem)
                    self.assertEqual(json.loads(json_path.read_text()), graph)
                    self.assertIn('n3["n3"]', mermaid_path.read_text())

    @unittest.skipUnless(shutil.which('tesseract'), 'Tesseract 5 is required for live OCR')
    def test_fresh_screenshot_needs_no_annotations_or_cached_detections(self):
        with TemporaryDirectory() as folder:
            screenshot = Path(folder) / 'user-diagram.png'
            im = Image.new('RGB', (390, 112), 'white')
            draw = ImageDraw.Draw(im)
            for box, label in [((12, 20, 120, 88), 'Start'), ((264, 20, 380, 88), 'Finish')]:
                draw.rectangle(box, outline='black', width=2)
                draw.text(((box[0] + box[2]) // 2, 54), label, fill='black', font_size=23, anchor='mm')
            draw.line((120, 54, 264, 54), fill='black', width=2)
            draw.polygon([(264, 54), (249, 48), (249, 60)], fill='black')
            im.save(screenshot)
            graph = recover(screenshot)
            self.assertEqual([n['label'] for n in graph['nodes']], ['Start', 'Finish'])
            self.assertEqual([(e['source'], e['target']) for e in graph['edges']], [('n1', 'n2')])

    def test_empty_detection_and_stale_cache(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'blank.png'
            Image.new('RGB', (50,50), 'white').save(path)
            graph = recover(path, dict(nodes=[], heads=[]))
            self.assertEqual(graph['nodes'], [])
            self.assertEqual(graph['edges'], [])
            self.assertEqual(to_mermaid(graph), 'flowchart TD\n')
            with self.assertRaisesRegex(ValueError, 'different image'):
                recover(path, dict(nodes=[], heads=[], image_sha256='incorrect'))

    @unittest.skipUnless(shutil.which('tesseract'), 'Tesseract 5 is required for live OCR')
    def test_fork_detector_recovers_both_destinations_from_raw_screenshot(self):
        data = Path(__file__).resolve().parents[1] / 'data' / 'generated-arrows'
        graph = recover(data / 'images' / 'test-branch-07-treatment.png', detector='fork-geometry')
        self.assertEqual(graph['methods']['tracer'], 'opencv_connectors')
        labels = {node['id']: node['label'] for node in graph['nodes']}
        destinations = {labels[e['target']] for e in graph['edges'] if labels[e['source']] == 'Parse'}
        self.assertEqual(destinations, {'Edit', 'Send'})
        self.assertEqual(len(labels), 8)

    def test_connector_tracer_uses_only_image_and_detected_boxes(self):
        from unittest.mock import patch

        with TemporaryDirectory() as folder:
            path = Path(folder) / 'user-image.png'
            Image.new('RGB', (120, 50), 'white').save(path)
            boxes = [dict(id='p', box=[1, 5, 20, 40]), dict(id='q', box=[90, 5, 115, 40])]
            detections = dict(nodes=boxes, heads=[])
            route = {('p', 'q'): [(20, 22), (89, 22)]}
            with patch('screenshot_recovery._read_nodes', return_value=['Open', 'Close']), \
                 patch('connector_tracing.trace_connectors', return_value=route) as trace:
                graph = recover(path, detections, tracer='connectors')
            trace.assert_called_once_with(path, boxes)
            self.assertEqual(graph['methods']['tracer'], 'opencv_connectors')
            self.assertIn('n1 --> n2', to_mermaid(graph))
            with self.assertRaisesRegex(ValueError, 'geometry'):
                recover(path, detections, detector='yolo', tracer='connectors')
