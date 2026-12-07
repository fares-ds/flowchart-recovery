"""Prepare offline references and score the 480-diagram FlowGen study."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import random
import re
from statistics import fmean, median

from PIL import Image, ImageDraw, ImageOps


ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "data" / "flowgen-study"
RESULTS = ROOT / "notebooks" / "ocr_engines" / "results" / "study"
ENGINES = {
    "tesseract": "Tesseract", "easyocr": "EasyOCR", "ppocr": "PP-OCRv6-small",
    "glm": "GLM-OCR", "paddle_vl": "PaddleOCR-VL-1.8",
}
METRICS = ("width", "height", "nodes", "arrows", "captions", "branches", "merges", "groups")
BOOTSTRAP_SEED = 2026
BOOTSTRAP_REPEATS = 10_000


def read_triples(path):
    parsed = []
    relations = {"connectedTo", "partOf"}
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        if not (line.startswith("<") and line.endswith(">")):
            raise ValueError(f"{path}, line {i}: expected <source, relation, target>")
        fields = [s.strip() for s in next(csv.reader([line[1:-1]], skipinitialspace=True, strict=True))]
        parsed.append((i, fields))
        if len(fields) == 3:
            relations.add(fields[1])
    triples = []
    for i, fields in parsed:
        if len(fields) > 3:
            # Some FlowGen exports leave commas inside node names unquoted.
            separators = [j for j in range(1, len(fields) - 1) if fields[j] in relations]
            if len(separators) == 1:
                j = separators[0]
                fields = [", ".join(fields[:j]), fields[j], ", ".join(fields[j + 1:])]
        if len(fields) != 3 or not all(fields):
            raise ValueError(f"{path}, line {i}: ambiguous or empty triple fields {fields!r}")
        triples.append(tuple(fields))
    return triples


def graph_reference(triples):
    groups = {target for _, rel, target in triples if rel == "partOf"}
    edges = [(a, "" if rel == "connectedTo" else rel, b)
             for a, rel, b in triples if rel != "partOf"]
    labels = {name for a, _, b in edges for name in (a, b)}
    labels.update(a for a, rel, _ in triples if rel == "partOf" and a not in groups)
    return labels, edges, groups


def describe(sample, ref):
    labels, edges, groups = graph_reference(ref["triples"])
    # Some Graphviz reference files repeat the node as its own container.
    # Their connection labels remain usable, but these files do not identify the groups.
    self_containment = any(a == b and rel == "partOf" for a, rel, b in ref["triples"])
    incoming, outgoing = defaultdict(set), defaultdict(set)
    for a, _, b in edges:
        incoming[b].add(a)
        outgoing[a].add(b)
    return {
        "id": sample["id"], "renderer": sample["renderer"], "difficulty": sample["difficulty"],
        "width": ref["width"], "height": ref["height"], "nodes": len(labels),
        "arrows": len(edges), "captions": sum(bool(label) for _, label, _ in edges),
        "branches": sum(len(dest) > 1 for dest in outgoing.values()),
        "merges": sum(len(src) > 1 for src in incoming.values()),
        "groups": None if self_containment else len(groups),
    }


def prepare(samples):
    cache = STUDY / "cache"
    refs = []
    examples = {}
    for s in samples:
        with Image.open(cache / s["image"]) as img:
            width, height = img.size
        refs.append({"id": s["id"], "width": width, "height": height,
                     "triples": read_triples(cache / s["triples"])})
        if s["split"] == "exploration":
            examples.setdefault((s["difficulty"], s["renderer"]), s)
    reference_path = STUDY / "references.jsonl"
    with reference_path.open("w", encoding="utf-8") as f:
        for ref in refs:
            print(json.dumps(ref, ensure_ascii=False, separators=(",", ":")), file=f)

    thumb = (252, 190)
    sheet = Image.new("RGB", (4 * 270, 3 * 242), "#f5f5f3")
    draw = ImageDraw.Draw(sheet)
    for row, difficulty in enumerate(("easy", "medium", "hard")):
        for col, renderer in enumerate(("mermaid", "graphviz", "plantuml", "diagrams")):
            s = examples[difficulty, renderer]
            x, y = 270 * col + 9, 242 * row + 5
            with Image.open(cache / s["image"]) as image:
                small = ImageOps.exif_transpose(image).convert("RGBA")
                small.thumbnail(thumb, Image.Resampling.LANCZOS)
                tile = Image.new("RGB", thumb, "white")
                tile.paste(small, ((thumb[0] - small.width)//2, (thumb[1] - small.height)//2), small)
            sheet.paste(tile, (x, y))
            draw.text((x, y + 194), f"{renderer} / {difficulty}", fill="#111111")
            draw.text((x, y + 210), Path(s["id"]).name, fill="#444444")
    sheet.save(STUDY / "exploration-gallery.jpg", quality=89)


def normalize(value):
    return " ".join(value.casefold().split())


def f1(hits, predicted, expected):
    return 2 * hits / (predicted + expected) if predicted + expected else 1.0


def ocr_scores(labels, items):
    gold = {normalize(name) for name in labels}
    items = [normalize(item) for item in items if item.strip()]
    matched = len(gold.intersection(items))
    transcript = " ".join(items)
    covered = sum(bool(re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", transcript)) for name in gold)
    return {
        "precision": matched / len(items) if items else 0.0,
        "recall": matched / len(gold) if gold else 0.0,
        "f1": f1(matched, len(items), len(gold)),
        "coverage": covered / len(gold) if gold else 0.0,
    }


def graph_features(labels, edges):
    triples = [(normalize(a), normalize(rel), normalize(b)) for a, rel, b in edges]
    return (
        Counter(map(normalize, labels)), Counter((a, b) for a, _, b in triples), Counter(triples),
    )


def graph_scores(labels, edges, graph):
    nodes = {node["id"]: node["label"] for node in graph["nodes"]}
    if len(nodes) != len(graph["nodes"]):
        raise ValueError("Repeated node ID in graph prediction")
    predicted_edges = [(nodes[e["source"]], e["label"], nodes[e["target"]]) for e in graph["edges"]]
    gold = graph_features(labels, edges)
    actual = graph_features(nodes.values(), predicted_edges)
    row = {"exact": int(gold == actual)}
    for name, expected, pred in zip(("node_f1", "directed_f1", "labeled_f1"), gold, actual):
        row[name] = f1((expected & pred).total(), pred.total(), expected.total())
    return row


def groups(rows):
    by_key = defaultdict(list)
    for row in rows:
        renderer, difficulty = row["renderer"], row["difficulty"]
        for key in (("all", "all"), (renderer, "all"), ("all", difficulty), (renderer, difficulty)):
            by_key[key].append(row)
    return by_key


def aggregate(rows, metrics):
    summary = []
    for (renderer, difficulty), members in groups(rows).items():
        status = Counter(r["status"] for r in members)
        result = dict(renderer=renderer, difficulty=difficulty, n=len(members), ok=status["ok"],
                      failed=status["error"], pending=status["pending"])
        # Only terminal outcomes enter published group scores. Engine failures score zero.
        for metric in metrics:
            if status["pending"]:
                value = None
            elif metric == "exact":
                value = sum(r.get(metric, 0) for r in members)
            else:
                value = fmean(r.get(metric, 0) for r in members)
            result["exact_count" if metric == "exact" else metric] = value
        result["limited"] = sum(r.get("limited", False) is True for r in members)
        result["truncated"] = sum(r.get("truncated", False) is True for r in members)
        summary.append(result)
    return summary


def paired_interval(rows, expected):
    differences = defaultdict(list)
    for row in rows:
        scores = row["scores"]
        if scores.keys() >= {"glm", "ppocr"}:
            differences[row["renderer"], row["difficulty"]].append(scores["glm"] - scores["ppocr"])
    n = sum(map(len, differences.values()))
    primary = dict(n=n, expected=expected, delta=None, lower=None, upper=None,
                   interpretation="Waiting for all paired held-out predictions.")
    if n != expected:
        return primary
    rng = random.Random(BOOTSTRAP_SEED)
    strata = list(differences.values())
    delta = sum(map(sum, strata)) / n
    boot = sorted(sum(sum(rng.choices(s, k=len(s))) for s in strata) / n for _ in range(BOOTSTRAP_REPEATS))
    lower, upper = boot[int(0.025 * len(boot))], boot[int(0.975 * len(boot)) - 1]
    if lower > 0:
        conclusion = "GLM-OCR has higher mean exact node-label F1 on this population."
    elif upper < 0:
        conclusion = "PP-OCRv6-small has higher mean exact node-label F1 on this population."
    else:
        conclusion = "The interval includes zero. The ranking is inconclusive."
    return dict(n=n, expected=expected, delta=delta, lower=lower, upper=upper, interpretation=conclusion)


def report(samples):
    lines = (STUDY / "references.jsonl").read_text(encoding="utf-8").splitlines()
    refs = {r["id"]: r for r in map(json.loads, lines)}
    if set(refs) != {s["id"] for s in samples} or len(lines) != len(samples):
        raise ValueError("Reference IDs differ from manifest")
    exploration = [describe(s, refs[s["id"]]) for s in samples if s["split"] == "exploration"]
    eda = []
    for (renderer, difficulty), members in groups(exploration).items():
        row = dict(renderer=renderer, difficulty=difficulty, diagrams=len(members))
        for metric in METRICS:
            observed = [r[metric] for r in members if r[metric] is not None]
            row[f"{metric}_median"] = median(observed) if observed else None
            if metric == "groups":
                row["groups_observed"] = len(observed)
        eda.append(row)
    result = dict(exploration_diagrams=exploration, eda=eda, ocr=[], graph=[])
    paired = {}
    for split in ("exploration", "heldout"):
        selected = {s["id"]: s for s in samples if s["split"] == split}
        for engine, display_name in ENGINES.items():
            path = RESULTS / split / f"{engine}.json"
            records = json.loads(path.read_text()) if path.exists() else {}
            if records.keys() - selected.keys():
                raise ValueError(f"Unexpected sample ID in {path}")
            ocr_rows, graph_rows = [], []
            for key, sample in selected.items():
                record = records.get(key, {"status": "pending"})
                status = record["status"]
                if status not in {"ok", "error", "pending"}:
                    raise ValueError(f"Unknown status {status} for {key} in {path}")
                row = dict(renderer=sample["renderer"], difficulty=sample["difficulty"], status=status)
                baseline_row = row.copy()
                if status == "ok":
                    labels, edges, _ = graph_reference(refs[key]["triples"])
                    row.update(ocr_scores(labels, record["items"]))
                    row["limited"] = record.get("reached_token_limit")
                    row["truncated"] = record.get("truncated")
                    if engine == "tesseract":
                        baseline_row.update(graph_scores(labels, edges, record["graph"]))
                if split == "heldout" and engine in {"glm", "ppocr"} and status != "pending":
                    pair = paired.setdefault(key, dict(renderer=row["renderer"], difficulty=row["difficulty"], scores={}))
                    pair["scores"][engine] = row.get("f1", 0)
                ocr_rows.append(row)
                graph_rows.append(baseline_row)
            for row in aggregate(ocr_rows, ("precision", "recall", "f1", "coverage")):
                result["ocr"].append(dict(split=split, engine=display_name, **row))
            if engine == "tesseract":
                for row in aggregate(graph_rows, ("node_f1", "directed_f1", "labeled_f1", "exact")):
                    result["graph"].append(dict(split=split, **row))
    result["primary"] = paired_interval(paired.values(), sum(s["split"] == "heldout" for s in samples))
    path = STUDY / "report.json"
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(result, ensure_ascii=False, indent=1, allow_nan=False) + "\n")
    temp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "report"])
    args = parser.parse_args()
    manifest = json.loads((STUDY / "manifest.json").read_text())
    (prepare if args.action == "prepare" else report)(manifest["samples"])
