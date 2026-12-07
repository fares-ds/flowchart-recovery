"""Fetch pinned OCR model files. The recovery API itself only reads local weights."""
import argparse
from hashlib import file_digest
from http.client import IncompleteRead
from pathlib import Path
from shutil import copyfileobj
import sys
from tempfile import TemporaryDirectory
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'notebooks'))
from crop_readers import WEIGHTS, has_weights, weight_path
from live_ocr import MODEL, REVISION, _SNAPSHOT_FILES

URLS = {
    'easyocr': 'https://github.com/JaidedAI/EasyOCR/releases/download/v1.3/english_g2.zip',
    'ppocr': 'https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6/rec/PP-OCRv6_rec_small.onnx',
}
GLM_FILES = (*_SNAPSHOT_FILES, '.gitattributes', 'README.md',
             '.eval_results/mdpbench.yaml', '.eval_results/olmocrbench.yaml')


def _download(url, payload):
    request = Request(url, headers={'User-Agent': 'flowchart-recovery/1'})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=90) as source, payload.open('wb') as output:
                copyfileobj(source, output)
                size = source.headers.get('Content-Length')
                if size is not None and output.tell() != int(size):
                    raise IncompleteRead(b'', int(size) - output.tell())
            return
        except HTTPError as exc:
            if exc.code != 429 and not 500 <= exc.code < 600:
                raise
            if attempt == 2:
                raise
        except (URLError, TimeoutError, ConnectionError, IncompleteRead):
            if attempt == 2:
                raise
        sleep(2 ** attempt)


def fetch_recognizer(engine):
    if has_weights(engine):
        return weight_path(engine)
    dest = weight_path(engine)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as temp:
        payload = Path(temp) / 'download'
        _download(URLS[engine], payload)
        model = payload
        if engine == 'easyocr':
            model = Path(temp) / dest.name
            with ZipFile(payload) as archive, archive.open(dest.name) as src, model.open('wb') as output:
                copyfileobj(src, output)
        with model.open('rb') as src:
            if file_digest(src, 'sha256').hexdigest() != WEIGHTS[engine][1]:
                raise ValueError(f'{engine} model SHA-256 does not match its pinned release.')
        model.replace(dest)
    return dest


def fetch_glm():
    from huggingface_hub import snapshot_download
    # The frozen reader opens the entire pinned snapshot offline. Populate the
    # four small repository metadata files too, including on older partial caches.
    try:
        cached = Path(snapshot_download(MODEL, revision=REVISION, local_files_only=True))
        if all((cached / file).is_file() for file in GLM_FILES):
            return cached
    except OSError:
        pass
    snapshot = Path(snapshot_download(MODEL, revision=REVISION))
    if not all((snapshot / file).is_file() for file in GLM_FILES):
        raise ValueError('The downloaded GLM snapshot is incomplete.')
    return snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('models', nargs='*', metavar='MODEL', help='easyocr, ppocr or glm (default: all three)')
    args = parser.parse_args()
    for engine in args.models or ('easyocr', 'ppocr', 'glm'):
        if engine not in (*URLS, 'glm'):
            parser.error(f'Unknown model: {engine}')
        print(f'Preparing {engine} recognition weights…', flush=True)
        path = fetch_glm() if engine == 'glm' else fetch_recognizer(engine)
        print(f'{engine} ready at {path}', flush=True)


if __name__ == '__main__':
    main()
