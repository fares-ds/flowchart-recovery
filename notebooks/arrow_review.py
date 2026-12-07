"""Local, human-reviewed connector annotations for notebook 04."""

import argparse
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from urllib.parse import parse_qs, urlsplit

from PIL import Image

from flowgen_study import ROOT, STUDY, graph_reference, read_triples


STORE = ROOT / "data" / "arrow-heads"
CACHE = STUDY / "cache"
ROUTE_TAGS = {"crossing", "shared", "dashed", "occluded", "ambiguous"}
WRITE_LOCK = Lock()


def samples():
    study = json.loads((STUDY / "manifest.json").read_text())["samples"]
    pilot = {}
    for row in study:
        if row["split"] == "exploration":
            pilot.setdefault((row["renderer"], row["difficulty"]), row)
    manifest = STORE / "manifest.json"
    fresh = json.loads(manifest.read_text()) if manifest.exists() else {}
    return [*pilot.values(), *fresh.get("samples", [])]


def review_path(sample):
    return STORE / "reviews" / (sample["id"] + ".json")


def suggestion_path(sample):
    return STORE / "suggestions" / (sample["id"] + ".json")


def verified_image(sample):
    path = CACHE / sample["image"]
    if sha256(path.read_bytes()).hexdigest() != sample["image_sha256"]:
        raise ValueError("PNG checksum differs from the manifest.")
    return path


def labels_for(sample):
    path = CACHE / sample["triples"]
    if sha256(path.read_bytes()).hexdigest() != sample["triples_sha256"]:
        raise ValueError("Reference checksum differs from the manifest.")
    return sorted(graph_reference(read_triples(path))[0])


@lru_cache(maxsize=4)
def _pilot_annotations(renderer):
    return json.loads((ROOT / "data" / "arrow-pilot" / (renderer + ".json")).read_text())


def pilot_nodes(sample):
    return _pilot_annotations(sample["renderer"]).get(sample["id"], {}).get("nodes")


def load_review(sample):
    path = review_path(sample)
    if path.exists():
        doc = json.loads(path.read_text())
        if doc["id"] != sample["id"] or doc["image_sha256"] != sample["image_sha256"]:
            raise ValueError("Saved review belongs to a different source image.")
        _require(doc.get("status") in ("draft", "reviewed") and type(doc.get("revision")) is int
                 and doc["revision"] >= 1, "Invalid saved review state.")
        with Image.open(verified_image(sample)) as im:
            _require(im.size == (doc["width"], doc["height"]), "Saved review image dimensions differ.")
        signed = doc["status"] == "reviewed"
        if signed:
            _require(isinstance(doc.get("reviewer"), str) and doc["reviewer"].strip()
                     and isinstance(doc.get("reviewed_at"), str)
                     and datetime.fromisoformat(doc["reviewed_at"]).tzinfo is not None,
                     "Missing reviewer or signoff timestamp.")
        validate(doc, sample, complete=signed)
        return doc
    with Image.open(verified_image(sample)) as im:
        width, height = im.size
    doc = dict(id=sample["id"], image_sha256=sample["image_sha256"], width=width,
               height=height, revision=0, status="draft", reviewer="", reviewed_at=None,
               nodes=pilot_nodes(sample) or [], heads=[], routes=[], notes="",
               provenance="Original PNG; notebook 03 node boxes where available.")
    suggestions = suggestion_path(sample)
    if suggestions.exists():
        data = json.loads(suggestions.read_text())
        if data["image_sha256"] != sample["image_sha256"]:
            raise ValueError("Geometry suggestions refer to a different image.")
        doc.update({key: data[key] for key in ("nodes", "heads", "routes", "provenance")})
    return doc


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _number(x):
    return type(x) in (int, float) and math.isfinite(x)


def _box(value, width, height):
    return (isinstance(value, list) and len(value) == 4 and all(_number(v) for v in value)
            and 0 <= value[0] < value[2] <= width and 0 <= value[1] < value[3] <= height)


def validate(doc, sample, *, complete=False):
    width, height = doc["width"], doc["height"]
    ids = {}
    for key in ("nodes", "heads", "routes"):
        items = doc[key]
        _require(isinstance(items, list), f"Invalid {key} list.")
        names = [r["id"] for r in items]
        _require(all(isinstance(i, str) and 0 < len(i) <= 100 for i in names)
                 and len(set(names)) == len(names), f"Duplicate or missing {key} ID.")
        ids[key] = set(names)
    for item in doc["nodes"] + doc["heads"]:
        _require(_box(item["box"], width, height), f"Invalid box for {item['id']}.")
    fixed = pilot_nodes(sample)
    if fixed is not None:
        _require(doc["nodes"] == fixed, "The reviewed pilot node boxes are fixed.")
    for node in doc["nodes"]:
        _require(isinstance(node["label"], str), "Invalid node label.")
    for r in doc["routes"]:
        _require(r["source"] in ids["nodes"] and r["target"] in ids["nodes"],
                 f"Choose both nodes for {r['id']}.")
        _require(r["head"] in ids["heads"], f"Choose the visible destination head for {r['id']}.")
        _require(_number(r["stroke_width"]) and 0 < r["stroke_width"] <= max(width, height),
                 "Use a positive shaft width in native pixels.")
        points = r["path"]
        _require(isinstance(points, list) and len(points) >= 2
                 and all(isinstance(p, list) and len(p) == 2 and all(_number(v) for v in p)
                         and 0 <= p[0] < width and 0 <= p[1] < height for p in points)
                 and any(p != points[0] for p in points), f"Invalid centerline for {r['id']}.")
        _require(isinstance(r.get("tags", []), list) and set(r.get("tags", [])) <= ROUTE_TAGS,
                 "Unknown route tag.")
    if complete:
        labels = [n["label"] for n in doc["nodes"]]
        _require(len(labels) == len(set(labels)) and set(labels) == set(labels_for(sample)),
                 "Every reference node label must be assigned to one reviewed node box.")
        _require(ids["heads"] == {r["head"] for r in doc["routes"]},
                 "Each reviewed head must belong to at least one route.")
        _require(doc["routes"] or doc["notes"].strip(), "Explain an image with no visible directed routes.")


def write_json(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as tmp:
        try:
            json.dump(doc, tmp, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            tmp.write("\n")
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            Path(tmp.name).unlink(missing_ok=True)
            raise
    os.replace(tmp.name, path)


class StaleReview(ValueError):
    pass


def update_review(sample, payload):
    """Accept a full editable draft; only an explicit signoff can complete it."""
    action = payload.get("action", "save")
    _require(action in ("save", "signoff", "reopen"), "Unknown review action.")
    with WRITE_LOCK:
        doc = load_review(sample)
        if doc["revision"] != payload.get("revision"):
            raise StaleReview("Another tab saved this page. Reload it before editing.")
        if action == "reopen":
            _require(doc["status"] == "reviewed", "Only a signed review can be reopened.")
            doc.update(status="draft", reviewer="", reviewed_at=None)
        else:
            _require(doc["status"] == "draft", "Reopen the signed review before editing.")
            for key in ("nodes", "heads", "routes", "notes"):
                doc[key] = payload[key]
            _require(isinstance(doc["notes"], str), "Invalid notes.")
            validate(doc, sample, complete=action == "signoff")
            if action == "signoff":
                name = payload.get("reviewer", "")
                _require(isinstance(name, str) and bool(name.strip()) and payload.get("confirmed") is True,
                         "Name the reviewer and confirm the original image was reviewed.")
                doc.update(status="reviewed", reviewer=name.strip(),
                           reviewed_at=datetime.now(timezone.utc).isoformat())
        doc["revision"] += 1
        write_json(review_path(sample), doc)
        return doc


def serve(port):
    catalog = {s["id"]: s for s in samples()}

    class Handler(BaseHTTPRequestHandler):
        def answer(self, status, body, content_type="application/json"):
            if content_type == "application/json":
                body = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def sample(self):
            key = parse_qs(urlsplit(self.path).query).get("id", [""])[0]
            if key not in catalog:
                raise ValueError("Unknown diagram ID.")
            return catalog[key]

        def local_host(self):
            port = self.server.server_port
            return self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")

        def do_GET(self):
            path = urlsplit(self.path).path
            try:
                _require(self.local_host(), "Use the printed loopback address.")
                if path == "/":
                    return self.answer(200, Path(__file__).with_suffix(".html").read_bytes(),
                                       "text/html; charset=utf-8")
                if path == "/catalog":
                    rows = []
                    for s in catalog.values():
                        file = review_path(s)
                        status = json.loads(file.read_text())["status"] if file.exists() else "draft"
                        rows.append(dict(id=s["id"], split=s["split"], status=status))
                    return self.answer(200, rows)
                if path == "/review":
                    s = self.sample()
                    return self.answer(200, dict(doc=load_review(s), labels=labels_for(s),
                                                 fixed_nodes=pilot_nodes(s) is not None))
                if path == "/image":
                    return self.answer(200, verified_image(self.sample()).read_bytes(), "image/png")
                self.answer(404, {"error": "Unknown resource."})
            except (ValueError, OSError, KeyError) as e:
                self.answer(400, {"error": str(e)})

        def do_POST(self):
            try:
                _require(urlsplit(self.path).path == "/review", "Unknown resource.")
                _require(self.local_host() and self.headers.get("X-Review-Editor") == "local",
                         "Open the editor at its printed loopback address.")
                _require(self.headers.get_content_type() == "application/json", "Expected JSON.")
                size = int(self.headers.get("Content-Length", 0))
                _require(0 < size <= 8_000_000, "Invalid annotation size.")
                doc = update_review(self.sample(), json.loads(self.rfile.read(size)))
                self.answer(200, dict(revision=doc["revision"], reviewer=doc["reviewer"],
                                      reviewed_at=doc["reviewed_at"], status=doc["status"]))
            except StaleReview as e:
                self.answer(409, {"error": str(e)})
            except (TypeError, ValueError, KeyError, OSError, IndexError) as e:
                self.answer(400, {"error": str(e)})

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"Review original diagrams at http://127.0.0.1:{server.server_port}/", flush=True)
        server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--prepare-suggestions", action="store_true",
                        help="prepare independent Graphviz draft geometry from pinned source files")
    parser.add_argument("--viz-module", type=Path, help="optional local @viz-js/viz CJS module")
    args = parser.parse_args()
    if args.prepare_suggestions:
        from arrow_review_layout import prepare
        prepare(samples(), args.viz_module)
    else:
        serve(args.port)


if __name__ == "__main__":
    main()
