"""Run with the API requirements and httpx installed."""
import asyncio
import hashlib
import io
import shutil
import threading
import unittest
from importlib.util import find_spec
from unittest.mock import patch

from PIL import Image
from PIL.PngImagePlugin import PngInfo

if not find_spec('fastapi') or not find_spec('httpx'):
    raise unittest.SkipTest('Install the API requirements and httpx to run the HTTP tests.')

from httpx import ASGITransport, AsyncClient

from app import main


def screenshot(fmt='PNG', size=(15, 22), **options):
    content = io.BytesIO()
    Image.new('L', size, 255).save(content, format=fmt, **options)
    return content.getvalue()


def status(glm, tesseract):
    return {
        'default_ocr': 'glm' if glm else ('tesseract' if tesseract else None),
        'engines': {
            'glm': {'available': glm, 'detail': 'Local GLM setup information.'},
            'tesseract': {'available': tesseract, 'detail': 'Local Tesseract setup information.'},
        },
    }


class RecoveryAPITest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.client = AsyncClient(transport=ASGITransport(app=main.app), base_url='http://test')
        self.addAsyncCleanup(self.client.aclose)

    async def post_image(self, content, ocr=None):
        return await self.client.post('/api/recover', files={'image': ('x.png', content, 'image/png')},
                                      data={'ocr': ocr} if ocr is not None else {})

    async def test_default_engine_preserves_empty_result(self):
        with patch.object(main, 'ocr_capabilities', return_value=status(False, True)):
            response = await self.post_image(screenshot())
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result['graph']['nodes'], [])
        self.assertEqual(result['graph']['edges'], [])
        self.assertEqual(result['graph']['methods']['ocr'], 'tesseract_eng_psm6')
        self.assertEqual(result['mermaid'], 'flowchart TD\n')

    async def test_schema_example_and_capabilities(self):
        local = status(True, True)
        with patch.object(main, 'ocr_capabilities', return_value=local):
            self.assertEqual((await self.client.get('/api/capabilities')).json(), local)
        schema = (await self.client.get('/openapi.json')).json()
        body = schema['paths']['/api/recover']['post']['requestBody']['content']
        self.assertEqual(body['multipart/form-data']['schema']['required'], ['image'])
        self.assertEqual((await self.client.get('/example.png')).content, main.SAMPLE_IMAGE.read_bytes())
        self.assertEqual((await self.client.get('/example.mmd')).text, main.SAMPLE_MERMAID.read_text())

    async def test_glm_preference_and_no_fallback_on_explicit_request(self):
        with patch.object(main, 'ocr_capabilities', return_value=status(True, True)):
            response = await self.post_image(screenshot())
            self.assertEqual(response.json()['graph']['methods']['ocr'], 'glm_ocr')
        for capabilities, requested, expected in [
            (status(False, True), 'glm', 503), (status(False, False), None, 503),
            (status(True, True), 'other', 422),
        ]:
            with self.subTest(requested=requested, capabilities=capabilities):
                with patch.object(main, 'ocr_capabilities', return_value=capabilities), patch.object(main, 'recover') as recover:
                    response = await self.post_image(screenshot(), requested)
                    self.assertEqual(response.status_code, expected, response.text)
                    self.assertTrue(response.json()['detail'])
                    recover.assert_not_called()

    async def test_exif_orientation_original_hash_and_temporary_file_cleanup(self):
        exif = Image.Exif()
        exif[274] = 6  # Rotate a 15 by 22 camera image to 22 by 15 for display.
        raw = screenshot('JPEG', exif=exif)
        with patch.object(main, 'ocr_capabilities', return_value=status(False, True)):
            with patch.object(main, 'recover', wraps=main.recover) as recover:
                response = await self.post_image(raw, 'tesseract')
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()['graph']['image'],
                         {'width': 22, 'height': 15, 'sha256': hashlib.sha256(raw).hexdigest()})
        self.assertFalse(recover.call_args.args[0].parent.exists())

    async def test_bad_uploads(self):
        broken = screenshot()[:-18]
        with patch.object(main, 'recover') as recover:
            for raw, expected in ((b'', 422), (b'not a png', 415), (screenshot('GIF'), 415),
                                  (broken, 422), (screenshot(size=(4001, 4000)), 413)):
                with self.subTest(size=len(raw)):
                    response = await self.post_image(raw)
                    self.assertEqual(response.status_code, expected, response.text)
            response = await self.client.post('/api/recover', content=b'abc')
            self.assertEqual(response.status_code, 415)
            response = await self.client.post('/api/recover', files={'other': ('x', screenshot(), 'image/png')})
            self.assertEqual(response.status_code, 422)
            response = await self.client.post('/api/recover', headers={'content-type': 'multipart/form-data'}, content=b'bad')
            self.assertEqual(response.status_code, 400)
            truncated = (b'--sample\r\nContent-Disposition: form-data; name="image"; filename="x"\r\n\r\n'
                         + screenshot() + b'\r\n--sample\r\nContent-Disposition: form-data; name="ocr"\r\n\r\nglm')
            response = await self.client.post('/api/recover', content=truncated,
                                              headers={'content-type': 'multipart/form-data; boundary=sample'})
            self.assertEqual(response.status_code, 400)
            recover.assert_not_called()

    async def test_exact_file_limit_and_oversized_uploads(self):
        # Build a valid PNG with an ancillary private chunk reaching exactly 10 MiB.
        metadata = PngInfo()
        metadata.add(b'prIv', bytes(main.MAX_FILE_BYTES - len(screenshot()) - 12))
        raw = screenshot(pnginfo=metadata)
        self.assertEqual(len(raw), main.MAX_FILE_BYTES)
        with patch.object(main, 'ocr_capabilities', return_value=status(False, True)):
            self.assertEqual((await self.post_image(raw)).status_code, 200)
            self.assertEqual((await self.post_image(raw + b'x')).status_code, 413)

        async def chunks():
            yield b'--test\r\nContent-Disposition: form-data; name="image"; filename="x"\r\n\r\n'
            for _ in range(11):
                yield bytes(1024 * 1024)

        # With no Content-Length the limit must still apply while streaming.
        response = await self.client.post('/api/recover', content=chunks(),
                                          headers={'content-type': 'multipart/form-data; boundary=test'})
        self.assertEqual(response.status_code, 413, response.text)

    async def test_overlap_returns_busy_and_failed_inference_cleans_up(self):
        started, release = threading.Event(), threading.Event()
        paths = []

        def unavailable(path, *, ocr):
            paths.append(path)
            started.set()
            if not release.wait(10):
                raise AssertionError('The concurrent request did not finish in time.')
            raise main.OCRUnavailable('The selected local model could not load.')

        with patch.object(main, 'ocr_capabilities', return_value=status(True, True)), patch.object(main, 'recover', unavailable):
            first = asyncio.create_task(self.post_image(screenshot()))
            try:
                self.assertTrue(await asyncio.to_thread(started.wait, 10))
                busy = await self.post_image(screenshot())
                self.assertEqual(busy.status_code, 429, busy.text)
                self.assertIn('retry-after', busy.headers)
                self.assertEqual((await self.client.get('/api/capabilities')).status_code, 200)
            finally:
                release.set()
                failed = await first
        self.assertEqual(failed.status_code, 503, failed.text)
        self.assertFalse(paths[0].parent.exists())
        self.assertFalse(main.RECOVERY_LOCK.locked())

    async def test_cancelling_request_keeps_busy_slot_until_inference_finishes(self):
        started, release = threading.Event(), threading.Event()

        def recover(path, *, ocr):
            started.set()
            release.wait(10)
            raise main.OCRUnavailable('Model interrupted.')

        with patch.object(main, 'ocr_capabilities', return_value=status(True, True)), patch.object(main, 'recover', recover):
            task = asyncio.create_task(self.post_image(screenshot()))
            try:
                self.assertTrue(await asyncio.to_thread(started.wait, 10))
                task.cancel()
                await asyncio.sleep(0)
                self.assertEqual((await self.post_image(screenshot())).status_code, 429)
            finally:
                release.set()
                await asyncio.gather(task, return_exceptions=True)
        self.assertFalse(main.RECOVERY_LOCK.locked())

    @unittest.skipUnless(shutil.which('tesseract'), 'Tesseract is required for the real sample.')
    async def test_both_live_engines_trace_the_same_nine_directed_routes(self):
        raw = (main.ROOT / 'data/flowgen-dev/graphviz_361.png').read_bytes()
        expected = {(f'n{i}', f'n{i + 1}') for i in range(1, 8)} | {('n1', 'n6'), ('n2', 'n7')}
        with patch.object(main, 'ocr_capabilities', return_value=status(True, True)):
            tesseract = await self.post_image(raw, 'tesseract')
            self.assertEqual(tesseract.status_code, 200, tesseract.text)
            graph = tesseract.json()['graph']
            self.assertEqual({(e['source'], e['target']) for e in graph['edges']}, expected)
            with patch('live_recovery.read_glm_crops', return_value=['glm label'] * len(graph['nodes'])):
                glm = await self.post_image(raw, 'glm')
        self.assertEqual(glm.status_code, 200, glm.text)
        second = glm.json()['graph']
        self.assertEqual(graph['methods']['tracer'], 'opencv_color_connectors_strict')
        self.assertEqual(second['methods']['tracer'], graph['methods']['tracer'])
        self.assertEqual([n['box'] for n in second['nodes']], [n['box'] for n in graph['nodes']])
        self.assertEqual(second['edges'], graph['edges'])
        self.assertTrue(all(n['label'] == 'glm label' for n in second['nodes']))

    @unittest.skipUnless(shutil.which('tesseract'), 'Tesseract is required for the real sample.')
    async def test_real_sample_recovers_the_saved_fork(self):
        response = await self.post_image(main.SAMPLE_IMAGE.read_bytes(), 'tesseract')
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        nodes = {node['id']: node['label'] for node in result['graph']['nodes']}
        branches = {nodes[e['target']] for e in result['graph']['edges'] if nodes[e['source']] == 'Parse'}
        self.assertEqual(branches, {'Edit', 'Send'})
        self.assertEqual(result['mermaid'], main.to_mermaid(result['graph']))
