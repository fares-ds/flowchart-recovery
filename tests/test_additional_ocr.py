"""Registration, local model files and crop recognition for the additional engines."""
from hashlib import sha256
from importlib.util import find_spec
import io
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch
from urllib.error import HTTPError

import numpy as np

from app import download_models
from crop_readers import NAMES, WEIGHTS, _lines, crop_without_connector_tips
from live_recovery import recover


class Response(io.BytesIO):
    headers = {}


class AdditionalOCRTest(unittest.TestCase):
    def test_glm_bootstrap_upgrades_partial_snapshot_then_reuses_it_offline(self):
        from live_ocr import _glm_snapshot
        model, revision = download_models.MODEL, download_models.REVISION
        for offline_probe_rejects_partial in (False, True):
            with self.subTest(strict=offline_probe_rejects_partial), TemporaryDirectory() as folder:
                root = Path(folder)
                for name in download_models._SNAPSHOT_FILES:
                    (root / name).touch()

                def snapshot(repo, *, revision, local_files_only=False):
                    if local_files_only:
                        if offline_probe_rejects_partial and not (root / '.gitattributes').exists():
                            raise FileNotFoundError('Incomplete cached snapshot')
                    else:
                        for name in download_models.GLM_FILES:
                            path = root / name
                            path.parent.mkdir(parents=True, exist_ok=True)
                            path.touch()
                    return folder

                fetch = Mock(side_effect=snapshot)
                hub = SimpleNamespace(snapshot_download=fetch)
                offline = call(model, revision=revision, local_files_only=True)
                with patch.dict(sys.modules, {'huggingface_hub': hub}), patch('live_ocr.find_spec', return_value=True):
                    self.assertEqual(download_models.fetch_glm(), root)
                    self.assertEqual(fetch.call_args_list, [offline, call(model, revision=revision)])
                    fetch.reset_mock()
                    self.assertEqual(download_models.fetch_glm(), root)
                    self.assertEqual(_glm_snapshot(), root)
                    self.assertEqual(fetch.call_args_list, [offline, offline])

    def test_download_publishes_only_verified_files_and_reuses_cache_offline(self):
        payload = b'test weights'
        expected = ('weights.onnx', sha256(payload).hexdigest())
        with TemporaryDirectory() as root, patch.dict(os.environ, FLOWCHART_MODEL_DIR=root), \
                patch.dict(WEIGHTS, ppocr=expected):
            with patch.object(download_models, 'urlopen', return_value=Response(b'truncated')):
                with self.assertRaisesRegex(ValueError, 'SHA-256'):
                    download_models.fetch_recognizer('ppocr')
            self.assertEqual(list((Path(root) / 'ppocr').iterdir()), [])
            with patch.object(download_models, 'urlopen', return_value=Response(payload)):
                path = download_models.fetch_recognizer('ppocr')
            self.assertEqual(path.read_bytes(), payload)
            with patch.object(download_models, 'urlopen', side_effect=AssertionError('network')):
                self.assertEqual(download_models.fetch_recognizer('ppocr'), path)

    def test_download_retries_temporary_http_error_then_succeeds(self):
        transient = HTTPError('https://example.invalid', 503, 'Unavailable', {}, None)
        permanent = HTTPError('https://example.invalid', 404, 'Missing', {}, None)
        with TemporaryDirectory() as folder, patch.object(download_models, 'sleep') as wait:
            path = Path(folder) / 'download'
            with patch.object(download_models, 'urlopen', side_effect=[transient, Response(b'complete')]):
                download_models._download('https://example.invalid', path)
            self.assertEqual(path.read_bytes(), b'complete')
            wait.assert_called_once_with(1)
            with patch.object(download_models, 'urlopen', side_effect=permanent) as fetch:
                with self.assertRaises(HTTPError):
                    download_models._download('https://example.invalid', path)
                self.assertEqual(fetch.call_count, 1)

    @unittest.skipUnless(find_spec('fastapi'), 'Install requirements-api.txt for API metadata.')
    def test_api_metadata_and_local_setup_for_missing_weights(self):
        from app import main
        with TemporaryDirectory() as root, patch.dict(os.environ, FLOWCHART_MODEL_DIR=root):
            caps = main.ocr_capabilities()
            self.assertEqual({k: v['name'] for k, v in caps['engines'].items()}, NAMES)
            for key in ('easyocr', 'ppocr'):
                self.assertFalse(caps['engines'][key]['available'])
                self.assertIn('download_models', caps['engines'][key]['detail'])
            schema = main.app.openapi()['paths']['/api/recover']['post']['requestBody']
            variants = schema['content']['multipart/form-data']['schema']['properties']['ocr']['enum']
            self.assertEqual(set(variants), set(caps['engines']))

    def test_recognition_inputs_include_both_lines_and_preserve_blank(self):
        gray = np.full((40, 60), 255, dtype=np.uint8)
        self.assertEqual(list(_lines(gray)), [])
        gray[5:12, 7:40] = 0
        gray[23:32, 8:35] = 0
        lines = list(_lines(gray))
        self.assertEqual(len(lines), 2)
        self.assertGreater(lines[0].shape[1], lines[1].shape[1])
        self.assertTrue(all(line[0, 0] == 255 for line in lines))

    def test_connector_cleanup_requires_a_continuing_stroke_and_another_text_line(self):
        gray = np.full((62, 82), 255, dtype=np.uint8)
        box = (8, 8, 74, 54)
        gray[6:9, 36] = 0  # Tiniest possible boundary glyph, with a stroke outside.
        original = gray[8:54, 8:74].copy()
        np.testing.assert_array_equal(crop_without_connector_tips(gray, box), original)
        gray[20:28, 24:49] = 0
        gray[34:41, 29:31] = 0  # A short second line.
        gray[53, 38] = 0  # A period on a separate line with no stroke outside.
        original = gray[8:54, 8:74].copy()
        expected = original.copy()
        expected[0, 36 - 8] = 255
        cleaned = crop_without_connector_tips(gray, box)
        np.testing.assert_array_equal(cleaned, expected)
        np.testing.assert_array_equal(gray[8:54, 8:74], original)
        self.assertEqual(len(list(_lines(cleaned))), 3)

    def test_two_extra_recognizers_share_native_geometry(self):
        image = Path(__file__).resolve().parents[1] / 'data/flowgen-dev/graphviz_361.png'
        graph = {}
        for engine in ('ppocr', 'easyocr'):
            with patch('live_recovery.read_extra_crops') as mock_read:
                def labels(crops, selected):
                    self.assertEqual(engine, selected)
                    self.assertTrue(all(p.is_file() for p in crops))
                    return [f'{selected} label'] * len(crops)
                mock_read.side_effect = labels
                graph[engine] = recover(image, ocr=engine)
                self.assertEqual(len(graph[engine]['nodes']), 8)
                self.assertEqual(len(graph[engine]['edges']), 9)
                self.assertTrue(all(n['label'] == engine + ' label' for n in graph[engine]['nodes']))
                self.assertEqual(mock_read.call_count, 1)
        self.assertEqual(graph['ppocr']['edges'], graph['easyocr']['edges'])
        self.assertNotEqual(graph['ppocr']['methods']['ocr'], graph['easyocr']['methods']['ocr'])
