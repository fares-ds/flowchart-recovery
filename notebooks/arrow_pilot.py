"""Load manual node boxes and compare directed connections for notebook 03."""

from hashlib import sha256
import json
from statistics import fmean

from PIL import Image

from flowgen_study import ROOT, STUDY, graph_reference, read_triples


def load_pilot():
    """Use the same first exploration image in each stratum as notebook 00."""
    manifest = json.loads((STUDY / "manifest.json").read_text())
    gallery = {}
    for sample in manifest["samples"]:
        if sample["split"] == "exploration":
            gallery.setdefault((sample["renderer"], sample["difficulty"]), sample)
    annotations = {}
    for renderer in sorted({renderer for renderer, _ in gallery}):
        path = ROOT / "data" / "arrow-pilot" / f"{renderer}.json"
        annotations.update(json.loads(path.read_text()))
    if annotations.keys() != {s["id"] for s in gallery.values()} or len(gallery) != 12:
        raise ValueError("The node annotations must cover exactly the twelve exploration gallery images.")

    pages = {}
    for sample in gallery.values():
        key = sample["id"]
        image = STUDY / "cache" / sample["image"]
        if not image.is_file():
            raise FileNotFoundError("From the project root, run: python data/flowgen-study/fetch.py")
        if sha256(image.read_bytes()).hexdigest() != sample["image_sha256"]:
            raise ValueError(f"Image checksum mismatch: {key}")
        data = annotations[key]
        with Image.open(image) as original:
            width, height = original.size
        if (width, height) != (data["width"], data["height"]):
            raise ValueError(f"Annotation dimensions differ from source PNG: {key}")
        nodes = data["nodes"]
        if len({n["id"] for n in nodes}) != len(nodes) or len({n["label"] for n in nodes}) != len(nodes):
            raise ValueError(f"Duplicate node ID or label: {key}")
        for node in nodes:
            x0, y0, x1, y1 = node["box"]
            if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
                raise ValueError(f"Node box outside source image: {key}, {node['id']}")
        pages[key] = dict(sample=sample, image=image, nodes=nodes)
    return pages


def reference_pairs(page):
    """Read edge annotations for scoring, after both predictors have run."""
    s = page["sample"]
    path = STUDY / "cache" / s["triples"]
    if sha256(path.read_bytes()).hexdigest() != s["triples_sha256"]:
        raise ValueError(f"Reference checksum mismatch: {s['id']}")
    labels, edges, _ = graph_reference(read_triples(path))
    ids = {n["label"]: n["id"] for n in page["nodes"]}
    if ids.keys() != labels:
        raise ValueError(f"Reference and manual labels disagree on {s['id']}: {ids.keys() ^ labels}")
    return {(ids[a], ids[b]) for a, _, b in edges}


def box_chord(a, b):
    """Draw a straight diagnostic arrow from one box boundary to the other."""
    def exit_point(box, toward):
        x0, y0, x1, y1 = box
        x, y = (x0 + x1) / 2, (y0 + y1) / 2
        dx, dy = (toward[0] + toward[2]) / 2 - x, (toward[1] + toward[3]) / 2 - y
        fraction = max(abs(dx) / ((x1-x0)/2), abs(dy) / ((y1-y0)/2), 1)
        return (x + dx / fraction, y + dy / fraction)
    return [exit_point(a, b), exit_point(b, a)]


def reading_order(nodes):
    ordered = sorted(nodes, key=lambda n: (n["box"][1], n["box"][0], n["id"]))
    return {(a["id"], b["id"]): box_chord(a["box"], b["box"])
            for a, b in zip(ordered, ordered[1:])}


def edge_errors(expected, predicted):
    gold, pred = set(expected), set(predicted)
    wrong, absent = pred - gold, gold - pred
    reversed_edges = {(a, b) for a, b in wrong if (b, a) in absent}
    return {"correct": pred & gold, "reversed": reversed_edges, "extra": wrong - reversed_edges,
            "missed": absent - {(b, a) for a, b in reversed_edges}}


def edge_score(expected, predicted):
    gold, pred = set(expected), set(predicted)
    hits = len(gold & pred)
    return dict(actual=len(gold), predicted=len(pred), hits=hits,
                precision=hits / len(pred) if pred else 0.0,
                recall=hits / len(gold) if gold else 0.0,
                f1=2 * hits / (len(gold) + len(pred)) if gold or pred else 0.0)


def summarize(rows, method):
    return {stat: fmean(row[method][stat] for row in rows) for stat in ("precision", "recall", "f1")}
