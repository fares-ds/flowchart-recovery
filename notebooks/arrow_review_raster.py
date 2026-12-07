"""Suggest node and arrowhead boxes from the native pixels for local human review."""

import csv
from difflib import SequenceMatcher
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image

from arrow_review import CACHE, STORE, labels_for, pilot_nodes, samples, suggestion_path, verified_image, write_json


def palette(text, renderer, rgb):
    fill_rule = r"\bfill:\s*#([a-f\d]{6})" if renderer == "mermaid" else r"\bas\s+\w+\s+#([a-f\d]{6})"
    fills = set(re.findall(fill_rule, text, re.I))
    fills.add("ececff" if renderer == "mermaid" else "f1f1f1")
    strokes = set(re.findall(r"(?:linkStyle\s+\d+\s+stroke:\s*|\[)#([a-f\d]{6})", text, re.I))
    strokes.update(["000000", "333333"])
    if renderer == "diagrams":
        # The supplied DOT often uses different colors from this renderer's PNG.
        swatch = Image.fromarray(rgb[::5, ::5].copy())
        counts = sorted(swatch.getcolors(swatch.width * swatch.height), reverse=True)
        fills = {bytes(c).hex() for n, c in counts[:30] if n > 30 and 150 < min(c) < 250}
        strokes.update(re.findall(r'->[^\n]*?\bcolor="?#([a-f\d]{6})', text, re.I))
    return fills, strokes


def mask_color(rgb, hex_color, tolerance):
    c = np.array(list(bytes.fromhex(hex_color)), dtype=np.int32)
    return cv2.inRange(rgb, tuple((c - tolerance).clip(0, 255).tolist()),
                       tuple((c + tolerance).clip(0, 255).tolist()))


def node_regions(rgb, colors):
    height, width = rgb.shape[:2]
    boundaries = np.zeros((height, width), np.uint8)
    boxes = []
    for color in sorted(colors):
        contours, _ = cv2.findContours(mask_color(rgb, color, 0), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if w < 24 or h < 14 or cv2.contourArea(contour) < 0.32 * w * h:
                continue
            boxes.append([max(0, x-1), max(0, y-1), min(width, x+w+1), min(height, y+h+1)])
            cv2.drawContours(boundaries, [contour], -1, 255, 2)
    return boxes, boundaries


def recognized_words(path):
    task = subprocess.run(["tesseract", str(path), "stdout", "-l", "eng", "--psm", "11", "tsv"],
                          check=True, capture_output=True, text=True)
    words = []
    for row in csv.DictReader(StringIO(task.stdout), delimiter="\t", quoting=csv.QUOTE_NONE):
        if row["level"] == "5" and row["text"].strip():
            x, y, w, h = (int(row[k]) for k in ("left", "top", "width", "height"))
            words.append((x, y, x+w, y+h, row["text"]))
    return words


def crop_text(rgb, boxes, renderer):
    # Small PlantUML type is easier to read after enlargement. A single multipage
    # Tesseract call keeps overhead down while giving each crop its own page ID.
    results = [""] * len(boxes)
    height, width = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    with TemporaryDirectory() as folder:
        files, indices = [], []
        for idx, (l, t, r, b) in enumerate(boxes):
            if r-l > 900 or b-t > 300:
                continue
            pad = 115 if renderer == "diagrams" else 4
            crop = gray[max(0, t+2):min(height, b-2), max(0, l-pad):min(width, r+pad)]
            # The Diagrams renderer lets its centered labels extend far past a node.
            if renderer == "diagrams" and crop.shape[0] > 45:
                cy = crop.shape[0]//2
                crop = crop[cy-21:cy+21]
            ink = cv2.threshold(crop, 108, 255, cv2.THRESH_BINARY)[1]
            enlarged = cv2.resize(ink, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            padded = cv2.copyMakeBorder(enlarged, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
            name = Path(folder) / f"crop-{idx}.png"
            Image.fromarray(padded).save(name)
            files.append(str(name))
            indices.append(idx)
        if not files:
            return results
        listing = Path(folder) / "pages.txt"
        listing.write_text("\n".join(files)+"\n")
        task = subprocess.run(["tesseract", str(listing), "stdout", "-l", "eng", "--psm", "6", "tsv"],
                              check=True, capture_output=True, text=True)
        for row in csv.DictReader(StringIO(task.stdout), delimiter="\t", quoting=csv.QUOTE_NONE):
            if row["level"] == "5":
                index = indices[int(row["page_num"])-1]
                results[index] += " " + row["text"]
    return results


def letters(label):
    return "".join(c for c in label.casefold() if c.isalnum())


def assign_labels(boxes, words, labels, crops):
    # Exact or near-exact OCR over the enclosed words. Ambiguous labels stay for the reviewer.
    proposals = []
    for box, crop in zip(boxes, crops):
        l, t, r, b = box
        found = letters(" ".join(w for x, y, u, v, w in words if l < (x+u)/2 < r and t < (y+v)/2 < b))
        readings = {text for text in (found, letters(crop)) if text}
        if not readings:
            continue
        rankings = sorted(((max(SequenceMatcher(None, text, letters(label)).ratio() for text in readings), label)
                           for label in labels), reverse=True)
        score, label = rankings[0]
        if score >= .88 and (len(rankings) == 1 or score - rankings[1][0] >= .08):
            proposals.append((-score, (r-l)*(b-t), label, box))
    nodes = {}
    for _, _, label, box in sorted(proposals):
        nodes.setdefault(label, dict(id=f"n{len(nodes)+1}", box=box, label=label))
    return list(nodes.values())


def head_regions(rgb, strokes, boundaries, words, padded_icons):
    # Tight, thick regions of connector ink close to a shape outline survive erosion.
    # A second, larger opening separates wide shafts from their tips on scaled-up renders.
    h, w = rgb.shape[:2]
    # Diagrams routes attach to invisible icon padding, often well outside the colored body.
    near_outline = (np.full((h, w), 255, np.uint8) if padded_icons else
                    cv2.dilate(boundaries, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33))))
    for l, t, r, b, _ in words:
        near_outline[t:b, l:r] = 0
    found = []
    for color in sorted(strokes):
        ink = mask_color(rgb, color, 6)
        for size in (3, 5):
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
            blobs = cv2.morphologyEx(ink, cv2.MORPH_OPEN, kernel)
            contours, _ = cv2.findContours(blobs, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                x, y, bw, bh = cv2.boundingRect(contour)
                if min(bw, bh) < 4 or max(bw, bh) > 23 or max(bw, bh) > 2.5 * min(bw, bh):
                    continue
                if not near_outline[y+bh//2, x+bw//2]:
                    continue
                hull = cv2.convexHull(contour)
                triangle_area, _ = cv2.minEnclosingTriangle(hull)
                if not triangle_area or cv2.contourArea(hull) / triangle_area < .64:
                    continue
                found.append([max(0, x-2), max(0, y-2), min(w, x+bw+2), min(h, y+bh+2)])
    picked = []
    for box in sorted(found, key=lambda p: -((p[2]-p[0]) * (p[3]-p[1]))):
        if any(min(box[2], b[2]) > max(box[0], b[0]) and min(box[3], b[3]) > max(box[1], b[1]) for b in picked):
            continue
        picked.append(box)
    return [dict(id=f"h{i}", box=b) for i, b in enumerate(sorted(picked), start=1)]


def prepare():
    manifest = json.loads((STORE / "manifest.json").read_text())
    sources = {s["id"]: s for s in [*manifest["samples"], *manifest["pilot_sources"]]}
    for s in samples():
        if s["renderer"] not in {"mermaid", "plantuml", "diagrams"}:
            continue
        previous = {}
        if s["renderer"] == "diagrams" and suggestion_path(s).exists():
            saved = json.loads(suggestion_path(s).read_text())
            if saved["image_sha256"] != s["image_sha256"]:
                raise ValueError(f"Geometry suggestions refer to a different PNG: {s['id']}")
            if saved["routes"]:
                continue
            previous = (saved.get("renderer_seeds", {}) if "raster" in saved["provenance"].lower()
                        else {k: saved[k] for k in ("nodes", "heads")})
        image = verified_image(s)
        ref = sources[s["id"]]
        source = (CACHE / ref["source"]).read_bytes()
        if sha256(source).hexdigest() != ref["source_sha256"]:
            raise ValueError(f"Unverified renderer source: {ref['source']}")
        with Image.open(image) as original:
            layer = original.convert("RGBA")
            rgb = np.array(Image.alpha_composite(Image.new("RGBA", layer.size, "white"), layer).convert("RGB"))
        fills, strokes = palette(source.decode(), s["renderer"], rgb)
        boxes, outline = node_regions(rgb, fills)
        words = recognized_words(image)
        fixed = pilot_nodes(s)
        if fixed is not None:
            nodes = fixed
        else:
            nodes = assign_labels(boxes, words, labels_for(s), crop_text(rgb, boxes, s["renderer"]))
            merged = {n["label"]: n for n in nodes}
            merged.update({n["label"]: n for n in previous.get("nodes", [])})
            nodes = [dict(n, id=f"n{i}") for i, n in enumerate(merged.values(), start=1)]
        heads = head_regions(rgb, strokes, outline, words, padded_icons=s["renderer"] == "diagrams")
        if previous.get("heads"):
            heads = previous["heads"]
        provenance = "Raster suggestions from the native PNG and pinned renderer source. Node boxes use notebook 03 marks on the pilot and fill contours with local Tesseract label matching on test images. Compact regions of connector ink are possible arrowheads. Check proposals, add missed heads and draw routes."
        draft = dict(image_sha256=s["image_sha256"], nodes=nodes, heads=heads, routes=[])
        if previous.get("heads") or (previous.get("nodes") and not fixed):
            provenance += " Existing renderer-aligned suggestions took priority when available."
            draft["renderer_seeds"] = previous
        write_json(suggestion_path(s), dict(draft, provenance=provenance))
        print(f"{s['id']}: {len(nodes)} nodes, {len(heads)} possible heads", flush=True)


if __name__ == "__main__":
    prepare()
