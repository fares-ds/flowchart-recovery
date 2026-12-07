from contextlib import nullcontext
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'notebooks'))
import crop_ocr_study
import live_ocr
import ocr_engines
from live_recovery import recover


class LiveOCRTests(unittest.TestCase):
    def test_live_glm_geometry_and_paths_match_published_fork_recovery(self):
        data = Path(__file__).resolve().parents[1] / 'data'
        image = data / 'generated-arrows/images/test-branch-07-treatment.png'
        baseline = json.loads((data / 'fork-study/example' / f'{image.stem}.json').read_text())
        readings = [n['ocr_text'] for n in baseline['nodes']]
        with patch('live_recovery.read_glm_crops', return_value=readings):
            graph = recover(image, ocr='glm')
        self.assertEqual(graph['methods']['ocr'], 'glm_ocr')
        baseline['methods'].update(ocr='glm_ocr', tracer='opencv_color_connectors_strict')
        self.assertEqual(graph, baseline)

    def test_glm_receives_notebook_09_pngs_with_blank_and_multiline_labels_in_order(self):
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            path = directory / 'fork.png'
            im = Image.new('RGBA', (110, 50), (0, 0, 0, 0))
            draw = ImageDraw.Draw(im)
            draw.rectangle((8, 5, 49, 41), fill='black')
            draw.text((14, 12), 'Hi', fill='white')
            im.save(path)
            nodes = [dict(id='a', box=[7, 4, 51, 42]), dict(id='b', box=[66, 6, 103, 45])]
            composited = Image.alpha_composite(Image.new('RGBA', im.size, 'white'), im).convert('RGB')
            with patch.object(crop_ocr_study, 'DATA', directory):
                reference = crop_ocr_study.save_crops(composited, nodes, directory / 'reference')

            def recognize(paths):
                for path, row in zip(paths, reference, strict=True):
                    self.assertEqual(path.read_bytes(), (directory / row['crop']).read_bytes())
                return ['Hi\nthere', '']

            with patch('live_recovery.read_glm_crops', side_effect=recognize) as glm, \
                 patch('live_recovery.detect_fork_geometry', return_value=dict(nodes=nodes)), \
                 patch('live_recovery.trace_color_connectors', return_value={('a', 'b'): [(51, 20), (65, 20)]}), \
                 patch('screenshot_recovery.shutil.which', return_value=None):
                graph = recover(path, ocr='glm')
            self.assertEqual(glm.call_count, 1)
            self.assertEqual(graph['methods']['ocr'], 'glm_ocr')
            self.assertEqual(graph['methods']['tracer'], 'opencv_color_connectors_strict')
            self.assertEqual([(n['ocr_text'], n['label']) for n in graph['nodes']],
                             [('Hi\nthere', 'Hi there'), ('', '')])
            self.assertEqual([(e['source'], e['target']) for e in graph['edges']], [('a', 'b')])
            self.assertFalse(glm.call_args.args[0][0].exists())

    def test_snapshot_probe_requires_complete_pinned_offline_checkpoint(self):
        with TemporaryDirectory() as folder:
            snapshot = Mock(return_value=folder)
            hub = SimpleNamespace(snapshot_download=snapshot)
            with patch.dict(sys.modules, {'huggingface_hub': hub}), patch('live_ocr.find_spec', return_value=True):
                with self.assertRaisesRegex(live_ocr.OCRUnavailable, 'complete'):
                    live_ocr._glm_snapshot()
                for filename in live_ocr._SNAPSHOT_FILES:
                    (Path(folder) / filename).touch()
                self.assertEqual(live_ocr._glm_snapshot(), Path(folder))
                snapshot.assert_called_with(live_ocr.MODEL, revision=live_ocr.REVISION, local_files_only=True)

    def test_missing_glm_dependency_uses_tesseract_only_with_english_installed(self):
        exe = '/local/tesseract'
        with patch('live_ocr._loaded_glm', None), patch('live_ocr.find_spec', return_value=None), \
             patch('live_ocr.shutil.which', return_value=exe), patch('live_ocr.subprocess.run') as langs:
            langs.return_value = SimpleNamespace(returncode=0, stdout='eng\nosd\n')
            status = live_ocr.ocr_capabilities()
            self.assertEqual(status['default_ocr'], 'tesseract')
            self.assertIn('torch', status['engines']['glm']['detail'])
            self.assertEqual(status['engines']['tesseract']['device'], 'cpu')
            langs.return_value.stdout = 'osd\n'
            self.assertIsNone(live_ocr.ocr_capabilities()['default_ocr'])

    def test_glm_loads_once_from_local_files_and_keeps_crop_order(self):
        worker = Mock(MAX_PIXELS=1024*1024)
        worker.torch.cuda.is_available.return_value = False
        worker.torch.backends.mps.is_available.return_value = False
        worker.torch.inference_mode.side_effect = nullcontext
        processor = worker.AutoProcessor.from_pretrained.return_value
        processor.image_processor.size = {}
        model = worker.AutoModelForImageTextToText.from_pretrained.return_value.to.return_value.eval.return_value
        model.device.type = 'cpu'
        worker.recognize.side_effect = lambda proc, mod, path: {'text': path.stem}
        directory = Path('/model-cache')
        with patch('live_ocr._loaded_glm', None), patch('live_ocr._glm_snapshot', return_value=directory), \
             patch.object(ocr_engines, 'crop_worker', worker, create=True):
            self.assertEqual(live_ocr.read_glm_crops([]), [])
            worker.AutoProcessor.from_pretrained.assert_not_called()
            self.assertEqual(live_ocr.read_glm_crops([Path('b.png'), Path('a.png')]), ['b', 'a'])
            self.assertEqual(live_ocr.read_glm_crops([Path('c.png')]), ['c'])
            worker.AutoProcessor.from_pretrained.assert_called_once_with(directory, local_files_only=True)
            worker.AutoModelForImageTextToText.from_pretrained.assert_called_once_with(
                directory, local_files_only=True, dtype=worker.torch.float32, attn_implementation='sdpa')
            self.assertEqual(processor.image_processor.size['longest_edge'], 1024*1024)
            with patch('live_ocr.shutil.which', return_value=None):
                status = live_ocr.ocr_capabilities()
            self.assertEqual(status['engines']['glm']['device'], 'cpu')
            self.assertEqual(status['default_ocr'], 'glm')
