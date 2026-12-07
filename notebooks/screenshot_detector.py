"""Find diagram node bodies and arrowheads locally from a screenshot alone."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from PIL import Image

from arrow_detector import detect as yolo


WORKER = Path(__file__).resolve()
DEFAULT_PYTHON = yolo.HERE / ".venv" / "bin" / "python"
DEFAULT_WEIGHTS = yolo.HERE / ".venv" / "yolo26m_best.pt"
NODE_CLASSES = {2: "terminator", 3: "data", 4: "process", 5: "decision", 6: "connection"}
SETTINGS = dict(node_classes=NODE_CLASSES, head_class=8, confidence=yolo.CONFIDENCE,
                tile=yolo.TILE, max_stride=yolo.STRIDE, merge_iou=yolo.MERGE_IOU,
                full_page_nodes=True, artificial_seam_margin=4,
                duplicate_containment=.90, min_duplicate_area_ratio=.55)


def _whole_or_tiles(image):
    """Offer full-page context for bodies crossing tile boundaries, plus native crops for tips."""
    width, height = image.size
    if max(width, height) > yolo.TILE:
        scale = yolo.TILE / max(width, height)
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        yield image.resize(size, Image.Resampling.LANCZOS), (0, 0, width, height), True
    for top in yolo.origins(height):
        for left in yolo.origins(width):
            region = (left, top, min(width, left + yolo.TILE), min(height, top + yolo.TILE))
            yield image.crop(region), region, False


def _native_box(box, view_size, region):
    left, top, right, bottom = region
    x, y, u, v = box
    sx, sy = (right-left) / view_size[0], (bottom-top) / view_size[1]
    result = [max(left, left + math.floor(x*sx)), max(top, top + math.floor(y*sy)),
              min(right, left + math.ceil(u*sx)), min(bottom, top + math.ceil(v*sy))]
    return result if result[2] > result[0] and result[3] > result[1] else None


def _truncated(box, region, size):
    left, top, right, bottom = region
    x, y, u, v = box
    margin = SETTINGS["artificial_seam_margin"]
    return ((left > 0 and x <= left + margin) or (top > 0 and y <= top + margin)
            or (right < size[0] and u >= right - margin) or (bottom < size[1] and v >= bottom - margin))


def _same_node(a, b):
    if yolo.overlap(a, b) > yolo.MERGE_IOU:
        return True
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    areas = [(u-x) * (v-y) for x, y, u, v in (a, b)]
    return (intersection >= SETTINGS["duplicate_containment"] * min(areas)
            and min(areas) >= SETTINGS["min_duplicate_area_ratio"] * max(areas))


def _merge(node_candidates, head_candidates):
    nodes = []
    for score, box, kind in sorted(node_candidates, reverse=True):
        if not any(_same_node(box, node["box"]) for node in nodes):
            nodes.append(dict(box=box, kind=kind, score=round(score, 6)))
    nodes.sort(key=lambda n: (n["box"][1], n["box"][0], n["box"][3], n["box"][2]))
    for idx, node in enumerate(nodes, 1):
        node["id"] = f"n{idx}"
    heads = []
    for score, box in sorted(head_candidates, reverse=True):
        if all(yolo.overlap(box, other) <= yolo.MERGE_IOU for other in heads):
            heads.append(box)
    return dict(nodes=nodes, heads=sorted(heads))


def detect_components(model, image_path):
    """Return half-open node and arrowhead boxes using pixels only."""
    import numpy as np
    import torch

    with Image.open(image_path) as original:
        rgba = original.convert("RGBA")
        image = Image.new("RGB", rgba.size, "white")
        image.paste(rgba, mask=rgba.getchannel("A"))
    node_candidates, head_candidates = [], []
    with torch.inference_mode():
        for view, region, full_page in _whole_or_tiles(image):
            tile = Image.new("RGB", (yolo.TILE, yolo.TILE), "white")
            tile.paste(view)
            tensor = torch.from_numpy(np.array(tile)).permute(2, 0, 1).unsqueeze(0).float().div_(255)
            predictions = model(tensor)[0]
            if predictions.ndim != 3 or predictions.shape[-1] != 6:
                raise ValueError("Unexpected end-to-end detection output")
            for x, y, u, v, score, label in predictions[0].tolist():
                if score < yolo.CONFIDENCE:
                    continue
                box = _native_box((x, y, u, v), view.size, region)
                if not box:
                    continue
                if label == 8 and not full_page:
                    head_candidates.append((score, box))
                elif label in NODE_CLASSES and not _truncated(box, region, image.size):
                    node_candidates.append((score, box, NODE_CLASSES[label]))
    return _merge(node_candidates, head_candidates)


def detect_image(image_path, detector_python=None):
    """Run the isolated detector from the normal notebook environment without loading torch there."""
    python = Path(detector_python) if detector_python else DEFAULT_PYTHON
    if not python.is_file():
        raise FileNotFoundError(f"Missing detector interpreter {python}. See {yolo.HERE / 'README.md'}")
    result = subprocess.run([str(python), str(WORKER), str(Path(image_path).resolve())],
                            capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"Screenshot detector failed: {result.stderr.strip() or result.stdout.strip()}")
    return json.loads(result.stdout)


def _load(weights):
    from contextlib import redirect_stdout
    config = Path(sys.prefix) / "detector-config"
    config.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(config))
    os.environ.setdefault("YOLO_CONFIG_DIR", str(config))
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    import torch
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    with redirect_stdout(sys.stderr):
        model = yolo.load_model(weights)
    if any(model.names.get(label) != kind for label, kind in NODE_CLASSES.items()):
        raise ValueError("The pinned detector has different node classes")
    return model


def _batch(split, model):
    settings = dict(SETTINGS, node_classes={str(k): v for k, v in NODE_CLASSES.items()})
    meta = dict(model=yolo.MODEL, revision=yolo.REVISION, weights_sha256=yolo.WEIGHT,
                detector_sha256=sha256(WORKER.read_bytes()).hexdigest(),
                runtime_sha256=sha256(Path(yolo.__file__).read_bytes()).hexdigest(),
                settings=settings, packages={p: version(p) for p in ("torch", "ultralytics", "numpy", "Pillow")})
    path = yolo.ROOT / "data" / "screenshot-study" / "yolo" / f"{split}-detections.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = yolo.selected(split)
    result = json.loads(path.read_text()) if path.exists() else {}
    images = result.get("images", {}) if result.get("metadata") == meta else {}
    for row in rows:
        key = row["id"]
        image = yolo.ROOT / "data" / "flowgen-study" / "cache" / row["image"]
        digest = sha256(image.read_bytes()).hexdigest()
        if digest != row["image_sha256"]:
            raise ValueError(f"PNG checksum mismatch: {key}")
        if images.get(key, {}).get("image_sha256") == digest:
            continue
        images[key] = dict(image_sha256=digest, **detect_components(model, image))
        yolo.publish(path, dict(metadata=meta, images=images))
        print(f"{split} {len(images)}/{len(rows)}", flush=True)
    if set(images) != {r["id"] for r in rows}:
        raise ValueError(f"Unexpected extra or missing images in {path}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("image", type=Path, nargs="?", help="run on any local screenshot")
    source.add_argument("--batch", choices=("pilot", "heldout"), help="run a reproducible screenshot-only benchmark")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    args = parser.parse_args()
    model = _load(args.weights)
    if args.batch:
        print(_batch(args.batch, model))
    else:
        print(json.dumps(detect_components(model, args.image)))


if __name__ == "__main__":
    main()
