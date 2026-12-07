"""Recover a screenshot with fork-aware boxes, local node OCR and notebook 10 arrow tracing."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image

from color_connector_tracing import trace_color_connectors
from crop_readers import NAMES, crop_without_connector_tips, read_extra_crops
from fork_geometry import detect_fork_geometry
from live_ocr import read_glm_crops
from screenshot_recovery import _prepare_crop, _read_nodes


def read_node_crops(path, nodes, *, ocr='glm'):
    """Read the same prepared crops for live recovery and offline comparisons."""
    with Image.open(path) as original:
        canvas = Image.new('RGBA', original.size, 'white')
        canvas.alpha_composite(original.convert('RGBA'))
        gray = np.asarray(canvas.convert('L'))
    with TemporaryDirectory(prefix='flowchart-crops-') as folder:
        crops = []
        for i, node in enumerate(nodes):
            left, top, right, bottom = node['box']
            crop = Path(folder) / f'{i}.png'
            region = gray[top:bottom, left:right] if ocr == 'glm' else crop_without_connector_tips(gray, node['box'])
            _prepare_crop(region).save(crop)
            crops.append(crop)
        if ocr == 'glm':
            return read_glm_crops(crops)
        return read_extra_crops(crops, ocr)


def recover(image_path, *, ocr):
    """Return labeled nodes and directed paths in native image coordinates."""
    path = Path(image_path)
    if ocr not in NAMES:
        raise ValueError(f'Unknown OCR engine: {ocr}')
    nodes = detect_fork_geometry(path)['nodes']
    with Image.open(path) as original:
        width, height = original.size
        if ocr != 'tesseract':
            readings = read_node_crops(path, nodes, ocr=ocr)
        else:
            # Keep the published reader's white background, English data and crop settings.
            canvas = Image.new('RGBA', original.size, 'white')
            canvas.alpha_composite(original.convert('RGBA'))
            readings = _read_nodes(canvas, nodes)
    boxes = [dict(id=node['id'], box=node['box']) for node in nodes]
    routes = trace_color_connectors(path, boxes)
    for node, text in zip(nodes, readings, strict=True):
        node.update(ocr_text=text, label=' '.join(text.split()))
    edges = []
    for (source, target), points in routes.items():
        path_xy = cv2.approxPolyDP(np.asarray(points, dtype=np.int32), 0.0, False).reshape(-1, 2)
        edges.append(dict(source=source, target=target, path=path_xy.tolist(), label=''))
    return dict(image=dict(sha256=sha256(path.read_bytes()).hexdigest(), width=width, height=height),
                methods=dict(detector='fork-geometry', tracer='opencv_color_connectors_strict',
                             ocr={'glm': 'glm_ocr', 'tesseract': 'tesseract_eng_psm6',
                                  'easyocr': 'easyocr_english_g2', 'ppocr': 'ppocr_v6_small'}[ocr]),
                nodes=nodes, edges=edges)
