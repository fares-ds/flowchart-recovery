"""Run the pinned YOLO26 arrow-end detector locally; emit native half-open xyxy boxes."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODEL = "tsumugi404/yolo26_flowchart_component"
REVISION = "ad0b876ba600cc5de319a971f7b45274e006b6fe"
WEIGHT = "7ee09df074c5d18983321edb664db6a5861eb2c3547d08fa7975b394152947a2"
TILE = 960
STRIDE = 800
CONFIDENCE = .25
MERGE_IOU = .45


def selected(split):
    data = ROOT / "data"
    folder = "flowgen-study" if split == "pilot" else "arrow-heads"
    samples = json.loads((data / folder / "manifest.json").read_text())["samples"]
    if split == "pilot":
        gallery = {}
        for row in samples:
            if row["split"] == "exploration":
                gallery.setdefault((row["renderer"], row["difficulty"]), row)
        samples = list(gallery.values())
    expected = 12 if split == "pilot" else 60
    if len(samples) != expected or len({r["id"] for r in samples}) != expected:
        raise ValueError(f"Expected {expected} distinct {split} images")
    return samples


def load_model(weight_path):
    if not weight_path.is_file():
        raise SystemExit(f"Missing {weight_path}. Download the pinned checkpoint as described in {HERE}/README.md")
    if sha256(weight_path.read_bytes()).hexdigest() != WEIGHT:
        raise ValueError("The supplied YOLO checkpoint has a different SHA-256")
    import torch
    from torch import nn
    from ultralytics.nn.modules.block import Attention, Bottleneck, C2PSA, C3k, C3k2, PSABlock, SPPF
    from ultralytics.nn.modules.conv import Concat, Conv, DWConv
    from ultralytics.nn.modules.head import Detect
    from ultralytics.nn.tasks import DetectionModel

    # The published file includes model objects. Load only the layers actually
    # required by this pinned architecture, without full pickle deserialization.
    layers = [nn.SiLU, nn.BatchNorm2d, nn.ModuleList, nn.Sequential, nn.Conv2d,
              nn.Identity, nn.MaxPool2d, nn.Upsample, Attention, Bottleneck,
              C2PSA, C3k, C3k2, Concat, Conv, DWConv, Detect, PSABlock, SPPF, DetectionModel]
    with torch.serialization.safe_globals(layers):
        checkpoint = torch.load(weight_path, weights_only=True, map_location="cpu")
    model = checkpoint.get("ema") or checkpoint["model"]
    model.float().eval()
    if model.names.get(8) != "arrow_end" or not model.end2end:
        raise ValueError("Expected an end-to-end YOLO detector with arrow_end at index 8")
    return model.fuse(verbose=False)


def origins(length):
    if length <= TILE:
        return [0]
    span = length - TILE
    steps = math.ceil(span / STRIDE)
    return [round(i * span / steps) for i in range(steps + 1)]


def overlap(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
    return w * h / (area - w * h) if area else 0.


def detect(model, image_path):
    import numpy as np
    from PIL import Image
    import torch

    with Image.open(image_path) as original:
        rgba = original.convert("RGBA")
        white = Image.new("RGBA", rgba.size, "white")
        white.alpha_composite(rgba)
        image = white.convert("RGB")
    width, height = image.size
    candidates = []
    for top in origins(height):
        for left in origins(width):
            right, bottom = min(width, left + TILE), min(height, top + TILE)
            page = Image.new("RGB", (TILE, TILE), "white")
            page.paste(image.crop((left, top, right, bottom)))
            tensor = torch.from_numpy(np.array(page)).permute(2, 0, 1).unsqueeze(0).float().div_(255)
            with torch.inference_mode():
                predictions = model(tensor)[0]
            if predictions.ndim != 3 or predictions.shape[-1] != 6:
                raise ValueError("Unexpected output from the end-to-end detection head")
            for x0, y0, x1, y1, confidence, class_id in predictions[0].tolist():
                if class_id == 8 and confidence >= CONFIDENCE:
                    box = [max(left, math.floor(left + x0)), max(top, math.floor(top + y0)),
                           min(right, math.ceil(left + x1)), min(bottom, math.ceil(top + y1))]
                    if box[0] < box[2] and box[1] < box[3]:
                        candidates.append((confidence, box))
    kept = []
    for _, box in sorted(candidates, reverse=True):
        if all(overlap(box, other) <= MERGE_IOU for other in kept):
            kept.append(box)
    return sorted(kept)


def publish(path, payload):
    content = (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode()
    with NamedTemporaryFile(mode="wb", dir=path.parent, delete=False) as temp:
        temp.write(content)
    Path(temp.name).replace(path)
    return sha256(content).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=["pilot", "heldout"])
    parser.add_argument("--weights", type=Path, default=HERE / ".venv" / "yolo26m_best.pt")
    parser.add_argument("--study-python", type=Path, default=ROOT / ".venv" / "bin" / "python",
                        help="Notebook environment for the held-out freeze check")
    args = parser.parse_args()
    if args.split == "heldout":
        if not args.study_python.is_file():
            parser.error(f"Notebook interpreter not found: {args.study_python}. Set --study-python.")
        check = subprocess.run([args.study_python, ROOT / "notebooks" / "arrow_experiment.py", "verify-freeze"])
        if check.returncode:
            raise SystemExit("Complete pilot review and freeze notebook 04 before running the held-out detector.")
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    config = Path(sys.prefix) / "detector-config"
    config.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(config))
    os.environ.setdefault("MPLCONFIGDIR", str(config))
    requirements = (HERE / "requirements.txt").read_bytes()
    packages = {}
    for line in requirements.decode().splitlines():
        name, pinned = line.split("==")
        packages[name] = version(name)
        if packages[name].split("+")[0] != pinned:
            parser.error(f"{name} {pinned} is required; found {packages[name]}. Install {HERE}/requirements.txt.")
    provenance = dict(split=args.split, model=MODEL, revision=REVISION, weights_sha256=WEIGHT,
                      detector_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                      requirements_sha256=sha256(requirements).hexdigest(), packages=packages,
                      settings=dict(device="cpu", tile=TILE, max_stride=STRIDE, class_id=8,
                                    confidence=CONFIDENCE, merge_iou=MERGE_IOU))
    import torch
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    model = load_model(args.weights)
    print(f"CPU inference with {MODEL}@{REVISION} on the {args.split} split", flush=True)
    detections = {}
    for row in selected(args.split):
        path = ROOT / "data" / "flowgen-study" / "cache" / row["image"]
        if sha256(path.read_bytes()).hexdigest() != row["image_sha256"]:
            raise ValueError(f"Image checksum mismatch: {row['id']}")
        boxes = detect(model, path)
        detections[row["id"]] = boxes
        print(f"{row['id']}: {len(boxes)} heads", flush=True)
    output = HERE / f"{args.split}-heads.json"
    provenance["images"] = len(detections)
    provenance["output_sha256"] = publish(output, detections)
    publish(output.with_suffix(".meta.json"), provenance)
    print(f"Saved {len(detections)} images to {output}")


if __name__ == "__main__":
    main()
