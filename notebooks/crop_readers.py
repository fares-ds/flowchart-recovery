"""Local recognition-only OCR for the already detected flowchart node crops."""
from functools import lru_cache
from hashlib import file_digest
from importlib.util import find_spec
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from live_ocr import OCRUnavailable, ocr_capabilities as base_capabilities


NAMES = {'glm': 'GLM-OCR', 'tesseract': 'Tesseract', 'ppocr': 'PP-OCRv6-small', 'easyocr': 'EasyOCR'}
WEIGHTS = {
    'easyocr': ('english_g2.pth', 'e2272681d9d67a04e2dff396b6e95077bc19001f8f6d3593c307b9852e1c29e8'),
    'ppocr': ('PP-OCRv6_rec_small.onnx', '6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884'),
}


def weight_path(engine):
    root = Path(os.environ.get('FLOWCHART_MODEL_DIR', Path.home() / '.cache' / 'flowchart-recovery'))
    return root / engine / WEIGHTS[engine][0]


@lru_cache(maxsize=8)
def _digest(path, file_size, last_change):
    # Checksum once per version of the file even when the UI polls capabilities.
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def has_weights(engine):
    path = weight_path(engine)
    try:
        st = path.stat()
        return _digest(path, st.st_size, st.st_ctime_ns) == WEIGHTS[engine][1]
    except OSError:
        return False


def ocr_capabilities():
    capabilities = base_capabilities()
    engines = capabilities['engines']
    for engine, dependencies in [('ppocr', ('onnxruntime',)), ('easyocr', ('easyocr', 'torch', 'torchvision'))]:
        installed = all(find_spec(name) is not None for name in dependencies)
        ready = installed and has_weights(engine)
        if not installed:
            detail = 'Install requirements-ocr.txt, then run python -m app.download_models ' + engine + '.'
        elif not ready:
            detail = f'Run python -m app.download_models {engine} to cache the verified recognition weights.'
        else:
            detail = 'Local recognition model ready. Runs on CPU.'
        engines[engine] = dict(available=ready, device='cpu' if ready else None, detail=detail)
    for engine, name in NAMES.items():
        engines[engine]['name'] = name
    capabilities['default_ocr'] = next((key for key in NAMES if engines[key]['available']), None)
    return capabilities


def crop_without_connector_tips(gray, box):
    """Remove a one-pixel tip at a node rim only when its stroke continues outside the box."""
    left, top, right, bottom = box
    crop = gray[top:bottom, left:right]
    if crop.shape[0] < 12:
        return crop
    threshold, binary = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    ink = binary == 0
    if ink.mean() >= 0.5:  # This check targets dark strokes on light nodes.
        return crop
    result = crop
    for rim, outside_y, direction in ((0, top - 1, -1), (-1, bottom, 1)):
        rows = ink if rim == 0 else ink[::-1]
        xs = np.flatnonzero(rows[0])
        if not len(xs) or xs[-1] - xs[0] > 2 or rows[1:7].any():
            continue
        if rows[7:].any(axis=1).sum() < 5 or not 0 <= outside_y + direction < gray.shape[0]:
            continue
        x1, x2 = left + xs[0], left + xs[-1] + 1
        first = min(outside_y, outside_y + direction)
        outside = gray[first:first + 2]
        stroke = outside[:, max(0, x1 - 1):x2 + 1].min(axis=1)
        background = np.median(outside[:, max(0, x1 - 5):x2 + 5], axis=1)
        if np.all(stroke <= threshold) and np.all(background - stroke >= 30):
            if result is crop:
                result = crop.copy()
            result[rim, xs] = crop[1 if rim == 0 else -2, xs]
    return result


def _lines(gray):
    """Find text rows in a prepared black-on-white label, returning one trimmed line at a time."""
    foreground = gray < 128
    rows = foreground.any(axis=1).astype(np.uint8)
    # Connect diacritics to their text row when separated by one or two pixels.
    rows = cv2.morphologyEx(rows[:, None], cv2.MORPH_CLOSE, np.ones((3, 1), np.uint8)).ravel()
    transitions = np.diff(np.r_[0, rows, 0].astype(np.int8))
    for top, bottom in zip(np.flatnonzero(transitions == 1), np.flatnonzero(transitions == -1)):
        columns = np.flatnonzero(foreground[top:bottom].any(axis=0))
        if len(columns):
            line = gray[top:bottom, columns[0]:columns[-1] + 1]
            pad = max(2, line.shape[0] // 8)
            yield cv2.copyMakeBorder(line, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)


class _PaddleReader:
    """Run the PP-OCRv6-small recognition graph with its embedded CTC alphabet."""
    def __init__(self, path):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name
        charset = self.session.get_modelmeta().custom_metadata_map['character'].splitlines()
        self.alphabet = ['', *charset, ' ']

    def __call__(self, line):
        # Model input is 3x48xW, normalized to [-1, 1] and padded with zeros.
        h, w = line.shape
        width = min(2400, max(1, int(np.ceil(48 * w / h))))
        resized = cv2.resize(line, (width, 48)).astype(np.float32) / 127.5 - 1
        batch = np.zeros((1, 3, 48, max(320, width)), dtype=np.float32)
        batch[0, :, :, :width] = resized
        scores = self.session.run(None, {self.input_name: batch})[0]
        ids = scores[0].argmax(axis=-1)
        # Standard CTC collapse: keep repeated characters separated by a blank.
        keep = (ids != 0) & np.r_[True, ids[1:] != ids[:-1]]
        return ''.join(self.alphabet[idx] for idx in ids[keep])


@lru_cache(maxsize=2)
def _reader(engine, path):
    try:
        if engine == 'ppocr':
            return _PaddleReader(path)
        import easyocr
        reader = easyocr.Reader(['en'], gpu=False, detector=False, download_enabled=False, quantize=False,
                                verbose=False, model_storage_directory=str(path.parent),
                                user_network_directory=str(path.parent))

        def recognize(line):
            h, w = line.shape
            if w > 48 * h:
                line = cv2.resize(line, (48 * h, h))
            return ' '.join(reader.recognize(line, detail=0, reformat=False))
        return recognize
    except (ImportError, OSError, RuntimeError, ValueError, KeyError) as exc:
        raise OCRUnavailable(f'Could not load {NAMES[engine]}. Check requirements-ocr.txt and the model cache.') from exc


def read_extra_crops(paths, engine):
    if not paths:
        return []
    if not has_weights(engine):
        raise OCRUnavailable(f'Run python -m app.download_models {engine} to cache the verified recognition weights.')
    reader = _reader(engine, weight_path(engine))
    texts = []
    for path in paths:
        with Image.open(path) as image:
            lines = _lines(np.asarray(image.convert('L')))
            texts.append('\n'.join(text for line in lines if (text := reader(line).strip())))
    return texts
