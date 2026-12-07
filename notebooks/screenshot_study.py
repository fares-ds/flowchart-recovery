"""Run screenshot-only recovery and separately score its saved graphs against FlowGen."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from statistics import fmean
import subprocess
from time import perf_counter

from arrow_detector.detect import publish, selected
from flowgen_study import ROOT, STUDY, f1, graph_reference, normalize, read_triples


DATA = ROOT / "data" / "screenshot-study"
METHODS = ("geometry", "yolo")
SPLITS = ("pilot", "heldout")


def digest(value):
    raw = json.dumps(value, separators=(",", ":"), sort_keys=True).encode()
    return sha256(raw).hexdigest()


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def detector_cache(method, split):
    if method == "geometry":
        return None
    path = DATA / method / f"{split}-detections.json"
    return json.loads(path.read_text())


def settings(method, detections):
    import cv2
    import numpy
    from PIL import __version__ as pillow_version
    files = ["screenshot_recovery.py", "arrow_tracing.py"]
    if method == "geometry":
        files.append("screenshot_geometry.py")
    else:
        files.extend(["head_tracing.py", "screenshot_detector.py"])
    metadata = dict(
        method=method,
        code={p: file_hash(ROOT / "notebooks" / p) for p in files},
        tesseract=subprocess.check_output(["tesseract", "--version"], text=True).splitlines()[0],
        opencv=cv2.__version__, numpy=numpy.__version__, pillow=pillow_version,
    )
    if detections is not None:
        details = detections["metadata"]
        if (details["detector_sha256"] != metadata["code"]["screenshot_detector.py"] or
                details["runtime_sha256"] != file_hash(ROOT / "notebooks" / "arrow_detector" / "detect.py")):
            raise ValueError("Cached detections came from another worker version; rerun the detector batch.")
        metadata["model"] = details
    return metadata


def predict(method, split):
    """Only image bytes (and optional cached pixel detections) enter recover()."""
    from screenshot_recovery import recover

    rows = selected(split)
    detected = detector_cache(method, split)
    if detected is not None and detected["images"].keys() != {s["id"] for s in rows}:
        raise ValueError("Incomplete detector output; generate the full split first.")
    config = settings(method, detected)
    signature = digest(config)
    folder = DATA / method
    folder.mkdir(parents=True, exist_ok=True)
    if split == "heldout":
        pilot_file = folder / "pilot.json"
        pilot = json.loads(pilot_file.read_text()) if pilot_file.is_file() else {}
        if (pilot.get("settings_sha256") != signature or
                set(pilot.get("images", {})) != {s["id"] for s in selected("pilot")}):
            raise ValueError("Run the same settings on all pilot images before the held-out evaluation.")
    path = folder / f"{split}.json"
    saved = json.loads(path.read_text()) if path.is_file() else {}
    if saved.get("settings_sha256") != signature:
        saved = dict(method=method, split=split, settings=config, settings_sha256=signature, images={})
    for row in rows:
        key = row["id"]
        image = STUDY / "cache" / row["image"]
        if file_hash(image) != row["image_sha256"]:
            raise ValueError(f"Image checksum differs on {key}.")
        boxes = detected["images"][key] if detected is not None else None
        if boxes is not None and boxes["image_sha256"] != row["image_sha256"]:
            raise ValueError(f"Detector output came from a different image on {key}.")
        geometry_hash = digest([boxes["nodes"], boxes["heads"]]) if boxes is not None else None
        previous = saved["images"].get(key)
        if previous and (previous["image_sha256"], previous["detections_sha256"]) == (row["image_sha256"], geometry_hash):
            continue
        started = perf_counter()
        graph = recover(image, detections=boxes, detector=method)
        saved["images"][key] = dict(image_sha256=row["image_sha256"], detections_sha256=geometry_hash,
                                    graph=graph, seconds=round(perf_counter() - started, 3))
        publish(path, saved)
        print(f"{method} {split} {len(saved['images'])}/{len(rows)} {key}", flush=True)


def metrics(hits, predicted, reference):
    return dict(hits=hits, predicted=predicted, reference=reference,
                precision=hits / predicted if predicted else 0., recall=hits / reference if reference else 0.,
                f1=f1(hits, predicted, reference))


def score(graph, triples):
    """Exact labels map at most one predicted node to each publisher node."""
    labels, edges, _ = graph_reference(triples)
    expected_labels = {normalize(s) for s in labels}
    expected_pairs = {(normalize(a), normalize(b)) for a, _, b in edges}

    found = set()
    matched = {}
    for n in graph["nodes"]:
        key = n["id"]
        if key in matched:
            raise ValueError("A predicted node ID appears more than once.")
        label = normalize(n["label"])
        matched[key] = None
        # The first detected instance of a duplicate text wins in serialized node order.
        # No endpoint or reference-edge information is used to break ties.
        if label and label in expected_labels and label not in found:
            matched[key] = label
            found.add(label)

    predicted = {(e["source"], e["target"]) for e in graph["edges"]}
    if any(a not in matched or b not in matched for a, b in predicted):
        raise ValueError("Predicted edge has a missing endpoint.")
    text_pairs = {(matched[a], matched[b]) for a, b in predicted}
    nodes = metrics(len(found), len(matched), len(expected_labels))
    arrows = metrics(len(text_pairs & expected_pairs), len(predicted), len(expected_pairs))
    exact = (nodes["hits"] == nodes["reference"] == nodes["predicted"]
             and arrows["hits"] == arrows["reference"] == arrows["predicted"])
    return dict(node=nodes, edge=arrows, exact=exact,
                unreadable_nodes=sum(not n["label"].strip() for n in graph["nodes"]))


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        for renderer in ("all", row["renderer"]):
            groups[row["split"], row["method"], renderer].append(row)
    summary = []
    for (split, method, renderer), members in sorted(groups.items()):
        group = dict(split=split, method=method, renderer=renderer, diagrams=len(members),
                     completed=len(members), exact_graphs=sum(m["exact"] for m in members),
                     unreadable_nodes=sum(m["unreadable_nodes"] for m in members))
        for name in ("node", "edge"):
            group[name] = {k: sum(m[name][k] for m in members) for k in ("hits", "predicted", "reference")}
            group[name].update({k: fmean(m[name][k] for m in members) for k in ("precision", "recall", "f1")})
        summary.append(group)
    return summary


def report(methods=METHODS, splits=SPLITS):
    diagrams = []
    for method in methods:
        signatures = set()
        for split in splits:
            selected_rows = selected(split)
            saved = json.loads((DATA / method / f"{split}.json").read_text())
            signatures.add(saved["settings_sha256"])
            if (saved["method"] != method or saved["split"] != split
                    or saved["settings_sha256"] != digest(saved["settings"])
                    or saved["images"].keys() != {row["id"] for row in selected_rows}):
                raise ValueError(f"Incomplete or mismatched {method} {split} predictions.")
            for row in selected_rows:
                result = saved["images"][row["id"]]
                path = STUDY / "cache" / row["triples"]
                if result["image_sha256"] != row["image_sha256"] or file_hash(path) != row["triples_sha256"]:
                    raise ValueError(f"Scoring inputs differ on {row['id']}.")
                scores = score(result["graph"], read_triples(path))
                diagrams.append(dict(id=row["id"], split=split, method=method, renderer=row["renderer"],
                                     difficulty=row["difficulty"], **scores))
        if len(signatures) > 1:
            raise ValueError(f"{method} used different settings across splits.")
    return dict(groups=summarize(diagrams), diagrams=diagrams)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    generate = commands.add_parser("predict", help="Run on screenshot pixels only.")
    generate.add_argument("--method", choices=METHODS, required=True)
    generate.add_argument("--split", choices=SPLITS, required=True)
    commands.add_parser("report", help="Recompute scores from published triples and all saved predictions.")
    args = parser.parse_args()
    if args.action == "predict":
        predict(args.method, args.split)
    else:
        result = report()
        publish(DATA / "report.json", result)
        for row in result["groups"]:
            if row["renderer"] == "all":
                print(f"{row['split']} {row['method']} ({row['diagrams']} diagrams): "
                      f"node-label F1 {row['node']['f1']:.1%}, directed-edge F1 {row['edge']['f1']:.1%}, "
                      f"{row['edge']['hits']}/{row['edge']['reference']} correct directed connections")


if __name__ == "__main__":
    main()
