"""Run a scored-box detector on notebook 04's native pilot image tiles."""
import math
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from arrow_detector.detect import MERGE_IOU, ROOT, STRIDE, TILE, origins, publish, selected

MIN_SCORE = 0.05
OUTPUT = ROOT / "data" / "arrow-vocabulary"


def native_detection(score, box, window):
    """Clip a model's tile-local box to real PNG pixels, discarding padding."""
    left, top, right, bottom = window
    x0, y0, x1, y1 = map(float, box)
    score = float(score)
    if not math.isfinite(score) or not 0 <= score <= 1 or not all(map(math.isfinite, (x0, y0, x1, y1))):
        raise ValueError("Detector returned a non-finite box or invalid probability")
    if score < MIN_SCORE or x0 >= x1 or y0 >= y1:
        return None
    native = [max(left, left + math.floor(x0)), max(top, top + math.floor(y0)),
              min(right, left + math.ceil(x1)), min(bottom, top + math.ceil(y1))]
    if native[0] >= native[2] or native[1] >= native[3]:
        return None
    return {"box": native, "score": score}


def merge_detections(candidates):
    """Greedy, descending-score NMS over the whole original image."""
    ranked = sorted(candidates, key=lambda item: (-item["score"], item["box"]))
    if not ranked:
        return []
    coords = np.asarray([item["box"] for item in ranked], dtype=float)
    areas = (coords[:, 2] - coords[:, 0]) * (coords[:, 3] - coords[:, 1])
    remaining = np.arange(len(ranked))
    kept = []
    while len(remaining):
        winner = remaining[0]
        kept.append(ranked[winner])
        other = remaining[1:]
        start = np.maximum(coords[winner, :2], coords[other, :2])
        end = np.minimum(coords[winner, 2:], coords[other, 2:])
        intersection = np.maximum(0, end - start).prod(axis=1)
        iou = intersection / (areas[winner] + areas[other] - intersection)
        remaining = other[iou <= MERGE_IOU]
    return kept


def pilot_tiles(image):
    for top in origins(image.height):
        for left in origins(image.width):
            window = (left, top, min(image.width, left + TILE), min(image.height, top + TILE))
            tile = Image.new("RGB", (TILE, TILE), "white")
            tile.paste(image.crop(window))
            yield window, tile


def run_detector(run, metadata, infer_tile):
    worker = {"dino-text": "dino.py", "owl-text": "owl.py", "owl-example": "owl.py"}[run]
    code_paths = [HERE / worker, HERE / "common.py", HERE.parent / "arrow_detector" / "detect.py"]
    hashes = {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest() for p in code_paths}
    meta = dict(metadata, tile=TILE, max_stride=STRIDE, min_score=MIN_SCORE, merge_iou=MERGE_IOU,
                worker_sha256=hashes)
    images = {}
    for row in selected("pilot"):
        path = ROOT / "data" / "flowgen-study" / "cache" / row["image"]
        if sha256(path.read_bytes()).hexdigest() != row["image_sha256"]:
            raise ValueError(f"Pilot PNG checksum mismatch for {row['id']}")
        with Image.open(path) as src:
            rgba = src.convert("RGBA")
            white = Image.new("RGBA", rgba.size, "white")
            white.alpha_composite(rgba)
            image = white.convert("RGB")
        started = perf_counter()
        candidates = []
        count = 0
        for window, tile in pilot_tiles(image):
            count += 1
            for score, box in infer_tile(tile):
                det = native_detection(score, box, window)
                if det is not None:
                    candidates.append(det)
        kept = merge_detections(candidates)
        seconds = perf_counter() - started
        images[row["id"]] = dict(image_sha256=row["image_sha256"], size=list(image.size),
                                 tiles=count, seconds=round(seconds, 3), detections=kept)
        print(f"{run}: {row['id']} | {count} tiles | {len(kept)} boxes | {seconds:.1f}s", flush=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    destination = OUTPUT / f"{run}.json"
    publish(destination, {"run": run, "metadata": meta, "images": images})
    return destination
