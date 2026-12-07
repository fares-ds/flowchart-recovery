"""Run locally with python -m uvicorn app.main:app --host 127.0.0.1."""
import asyncio
import hashlib
import logging
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser

from .schemas import Capabilities, Recovery

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'notebooks'))
from crop_readers import NAMES, ocr_capabilities
from live_ocr import OCRUnavailable
from live_recovery import recover
from screenshot_recovery import to_mermaid

MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_BODY_BYTES = MAX_FILE_BYTES + 64 * 1024  # Allow room for multipart headers and the OCR field.
MAX_PIXELS = 16_000_000
SAMPLE_NAME = 'test-branch-07-treatment'
SAMPLE_IMAGE = ROOT / 'data' / 'generated-arrows' / 'images' / f'{SAMPLE_NAME}.png'
SAMPLE_MERMAID = ROOT / 'data' / 'fork-study' / 'example' / f'{SAMPLE_NAME}.mmd'
RECOVERY_LOCK = Lock()
logger = logging.getLogger(__name__)

app = FastAPI(title='Flowchart Recovery', version='1.0', docs_url=None, redoc_url=None)


@app.get('/api/capabilities')
def capabilities() -> Capabilities:
    """Report locally installed OCR engines and the preferred available engine."""
    return ocr_capabilities()


class _UploadParser(MultiPartParser):
    complete = False

    def on_end(self):
        self.complete = True


async def _upload_form(request):
    if request.headers.get('content-type', '').partition(';')[0].strip().lower() != 'multipart/form-data':
        raise HTTPException(415, 'Send the screenshot as a multipart image field.')
    content_length = request.headers.get('content-length')
    if content_length is not None:
        try:
            length = int(content_length)
            if length < 0:
                raise ValueError
        except ValueError:
            raise HTTPException(400, 'Invalid Content-Length header.') from None
        if length > MAX_BODY_BYTES:
            raise HTTPException(413, 'The upload exceeds the 10 MiB image limit.')

    async def bounded_stream():
        received = 0
        async for chunk in request.stream():
            received += len(chunk)
            if received > MAX_BODY_BYTES:
                raise HTTPException(413, 'The upload exceeds the 10 MiB image limit.')
            yield chunk
        # python-multipart accepts EOF mid-form. Raise during parse so even an
        # unfinished file part gets closed and a truncated OCR choice is rejected.
        if not parser.complete:
            raise MultiPartException('The multipart upload ended before its closing boundary.')

    parser = _UploadParser(request.headers, bounded_stream(), max_files=1, max_fields=1, max_part_size=1024)
    try:
        return await parser.parse()
    except MultiPartException as exc:
        raise HTTPException(400, exc.message) from exc


def _prepare_image(stream, destination):
    """Verify original bytes, then write a single image in displayed pixel coordinates."""
    digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    stream.seek(0)
    try:
        with Image.open(stream, formats=('PNG', 'JPEG')) as image:
            if image.width * image.height > MAX_PIXELS:
                raise HTTPException(413, 'The screenshot exceeds 16 million pixels.')
            if getattr(image, 'is_animated', False):
                raise HTTPException(415, 'Upload a single-frame PNG or JPEG screenshot.')
            image.verify()
        stream.seek(0)
        with Image.open(stream, formats=('PNG', 'JPEG')) as image:
            ImageOps.exif_transpose(image, in_place=True)
            rgba = image.convert('RGBA')
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, 'The screenshot exceeds 16 million pixels.') from exc
    except UnidentifiedImageError as exc:
        raise HTTPException(415, 'Upload a readable PNG or JPEG screenshot.') from exc
    except (OSError, ValueError, SyntaxError) as exc:
        raise HTTPException(422, 'The screenshot could not be decoded. Export it again as PNG or JPEG.') from exc
    with rgba:
        rgba.save(destination, format='PNG')
    return digest


def _recover_upload(upload, requested):
    if requested is not None and requested not in NAMES:
        raise HTTPException(422, 'Choose an OCR engine from ' + ', '.join(NAMES) + '.')
    with TemporaryDirectory(prefix='flowchart-upload-') as folder:
        path = Path(folder) / 'screenshot.png'
        digest = _prepare_image(upload.file, path)
        local = ocr_capabilities()
        engine = requested or local['default_ocr']
        if engine is None:
            raise HTTPException(503, 'No local OCR engine is available. Check /api/capabilities for setup instructions.')
        if not local['engines'][engine]['available']:
            raise HTTPException(503, local['engines'][engine]['detail'])
        try:
            graph = recover(path, ocr=engine)
            graph['image']['sha256'] = digest
            return dict(graph=graph, mermaid=to_mermaid(graph))
        except OCRUnavailable as exc:
            raise HTTPException(503, str(exc)) from exc
        except Exception as exc:
            logger.exception('Local graph recovery failed')
            raise HTTPException(500, 'Recovery failed. Check the local server log for details.') from exc


UPLOAD_SCHEMA = {
    'requestBody': {'required': True, 'content': {'multipart/form-data': {'schema': {
        'type': 'object',
        'required': ['image'],
        'properties': {
            'image': {'type': 'string', 'format': 'binary', 'description': 'PNG or JPEG, up to 10 MiB and 16 MP.'},
            'ocr': {'type': 'string', 'enum': list(NAMES), 'description': 'Defaults to the preferred available engine.'},
        },
    }}}},
}


@app.post('/api/recover', openapi_extra=UPLOAD_SCHEMA)
async def recover_diagram(request: Request) -> Recovery:
    """Recover nodes, directed paths and Mermaid source from one screenshot."""
    if not RECOVERY_LOCK.acquire(blocking=False):
        raise HTTPException(429, 'Another screenshot is being recovered. Try again when it finishes.',
                            headers={'Retry-After': '1'})
    try:
        form = await _upload_form(request)
        try:
            if len(form.multi_items()) != len(form):
                raise HTTPException(422, 'Send each multipart field once.')
            upload = form.get('image')
            if not isinstance(upload, UploadFile) or not upload.size:
                raise HTTPException(422, 'The image field must contain a PNG or JPEG file.')
            if upload.size > MAX_FILE_BYTES:
                raise HTTPException(413, 'The screenshot exceeds 10 MiB.')
            if form.keys() - {'image', 'ocr'}:
                raise HTTPException(422, 'The supported fields are image and ocr.')
            worker = asyncio.create_task(run_in_threadpool(_recover_upload, upload, form.get('ocr')))
            try:
                return await asyncio.shield(worker)
            except asyncio.CancelledError:
                # An ASGI cancellation cannot stop native inference. Keep its
                # upload open and its busy slot reserved until the worker exits.
                await asyncio.gather(worker, return_exceptions=True)
                raise
        finally:
            await form.close()
    finally:
        RECOVERY_LOCK.release()


@app.get('/example.png', include_in_schema=False)
def example_png():
    return FileResponse(SAMPLE_IMAGE, media_type='image/png')


@app.get('/example.mmd', include_in_schema=False)
def example_mermaid():
    return FileResponse(SAMPLE_MERMAID, media_type='text/plain')


app.mount('/', StaticFiles(directory=ROOT / 'web', html=True), name='web')
