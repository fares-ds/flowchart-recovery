"""Prepare optional, pixel-checked DOT geometry for the blind annotation editor."""

from collections import defaultdict
from hashlib import sha256
import json
import re
from pathlib import Path
import shutil
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageColor

from arrow_review import (CACHE, STORE, labels_for, pilot_nodes, suggestion_path,
                          verified_image, write_json)


def render(source, module):
    # A subset of the released Diagrams DOT has unquoted multiword cluster IDs.
    # Quote that declaration in memory, retaining the pinned source file verbatim.
    text = re.sub(r'(?m)^(\s*subgraph\s+)(cluster_[^"{}\n]*? [^"{}\n]+?)\s*\{',
                  lambda m: m[1] + json.dumps(m[2].strip()) + " {", source.read_text())
    if module:
        # Graphviz WebAssembly has its own bundled font metrics. Layout can drift
        # even for byte-identical DOT. Always register against the published PNG.
        script = ("const fs=require('node:fs');const viz=require(process.argv[1]);"
                  "viz.instance().then(v=>console.log(JSON.stringify("
                  "v.renderJSON(fs.readFileSync(0,'utf8')))));")
        command = ["node", "-e", script, str(module.resolve())]
    else:
        if not shutil.which("dot"):
            raise RuntimeError("Install Graphviz dot or pass --viz-module with the local viz.cjs path.")
        command = ["dot", "-Tjson"]
    return json.loads(subprocess.check_output(command, input=text.encode(), stderr=subprocess.PIPE, timeout=90))


def color(value):
    try:
        return ImageColor.getrgb(value)[:3]
    except (ValueError, TypeError):
        return None


def fill_boxes(rgb, fill):
    mask = cv2.inRange(rgb, fill, fill)
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    height, width = rgb.shape[:2]
    return [[max(0, int(x)-1), max(0, int(y)-1),
             min(width, int(x+w)+1), min(height, int(y+h)+1)]
            for x, y, w, h, area in stats[1:] if area >= 180 and w >= 15 and h >= 10]


def _geometry(node):
    center = np.array([float(v) for v in node["pos"].split(",")])
    size = np.array([float(node["width"]), float(node["height"])]) * 72
    return center, size


def align_nodes(layout, rgb, known, labels):
    height, width = rgb.shape[:2]
    x0, y0, x1, y1 = map(float, layout["bb"].split(","))
    nodes = [n for n in layout.get("objects", []) if n.get("pos") and n.get("label") in labels]
    scale = np.array([width / (x1-x0+8), height / (y1-y0+8)])
    actual = {n["label"]: n for n in known or []}
    proposals, choices = {}, []
    if known is None:
        fills = {}
        for i, n in enumerate(nodes):
            fill = color(n.get("fillcolor"))
            if not fill:
                continue
            if fill not in fills:
                fills[fill] = fill_boxes(rgb, fill)
            center, size = _geometry(n)
            expected = np.array([center[0]-x0+4, y1-center[1]+4])*scale
            for b in fills[fill]:
                a, c = np.array(b[:2]), np.array(b[2:])
                delta = ((a+c)/2-expected) / np.maximum(size*scale, 36)
                ratio = (c-a) / (size*scale)
                if np.max(np.abs(delta)) < 1.5 and .45 < ratio.min() and ratio.max() < 1.9:
                    cost = np.linalg.norm(delta) + np.linalg.norm(np.log(ratio))*.5
                    choices.append((cost, i, tuple(b)))
        used = set()
        for _, i, b in sorted(choices):
            n = nodes[i]
            if b not in used and n["label"] not in actual:
                actual[n["label"]] = dict(id=f"n{i+1}", label=n["label"], box=list(b))
                used.add(b)
    for n in nodes:
        if n["label"] in actual:
            proposals[n["_gvid"]] = (n, actual[n["label"]])
    return proposals, known if known is not None else list(actual.values())


def project(points, source_node):
    n, annotation = source_node
    center, size = _geometry(n)
    b = np.array(annotation["box"], dtype=float)
    xy = (np.array(points)-center)/size
    return (b[2:]+b[:2])/2 + xy * (b[2:]-b[:2]) * [1,-1]


def bezier(points):
    samples = [points[0]]
    t = np.linspace(0, 1, 33)[1:, None]
    for i in range(1, len(points)-2, 3):
        a,b,c,d = points[i-1:i+3]
        samples.extend((1-t)**3*a + 3*(1-t)**2*t*b + 3*(1-t)*t*t*c + t**3*d)
    return np.array(samples)


def extract(layout, rgb, known, labels):
    aligned, nodes = align_nodes(layout, rgb, known, labels)
    h, w = rgb.shape[:2]
    heads, routes = [], []
    support_masks = {}
    for edge in layout.get("edges", []):
        first, last = aligned.get(edge["tail"]), aligned.get(edge["head"])
        ink = color(edge.get("color", "black"))
        polygons = [d["points"] for d in edge.get("_hdraw_", []) if d["op"] == "P"]
        curves = [np.array(d["points"]) for d in edge.get("_draw_", []) if d["op"] in ("b", "B")]
        if not first or not last or not ink or len(polygons)!=1 or len(curves)!=1:
            continue
        # Anchor each end to the corresponding observed node box. Interpolate the
        # change in warp along the curve and then test the result against real ink.
        raw = bezier(curves[0])
        if len(raw)<2:
            continue
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(raw, axis=0), axis=1))]
        if not d[-1]:
            continue
        mix = (d/d[-1])[:,None]
        route = project(raw,first)*(1-mix) + project(raw,last)*mix
        polygon = project(polygons[0], last)
        # Graphviz's head polygon is ordered left shoulder, tip, right shoulder.
        if len(polygon)!=3:
            continue
        tip = polygon[1]
        route = np.vstack((route,tip))
        if np.any(np.min(route,axis=0)<0) or np.any(np.max(route,axis=0)>[w-1,h-1]):
            continue
        if ink not in support_masks:
            lo = tuple(max(x-12,0) for x in ink)
            hi = tuple(min(x+12,255) for x in ink)
            raw_mask = cv2.inRange(rgb, lo, hi)
            support_masks[ink] = cv2.dilate(raw_mask, np.ones((5,5), np.uint8))
        mask = support_masks[ink]
        ends = np.vstack((polygon, polygon.mean(axis=0), (polygon+polygon.mean(axis=0))/2))
        ij = np.rint(ends).astype(int)
        if (ij.min()<0 or np.any(ij.max(axis=0)>=[w,h])
                or np.mean(mask[ij[:,1],ij[:,0]]>0)<.85):
            continue
        arc = np.r_[0,np.cumsum(np.linalg.norm(np.diff(route,axis=0),axis=1))]
        ticks = np.arange(0,arc[-1],1.)
        if len(ticks)<4:
            continue
        sampled = np.rint(np.stack([np.interp(ticks,arc,route[:,j]) for j in (0,1)], axis=1)).astype(int)
        supported = mask[sampled[:,1],sampled[:,0]] > 0
        dashed = "dashed" in edge.get("style","")
        if supported.mean() < (.60 if dashed else .88):
            continue
        low = np.maximum(np.floor(polygon.min(axis=0)).astype(int)-1,0)
        high = np.minimum(np.ceil(polygon.max(axis=0)).astype(int)+2,[w,h])
        head_id = f"h{len(heads)+1}"
        heads.append(dict(id=head_id, box=[*low.tolist(),*high.tolist()]))
        poly = cv2.approxPolyDP(route.astype(np.float32), .5, False).reshape(-1,2)
        path = np.round(poly, 1).tolist()
        ink_scale = np.mean(np.array(last[1]["box"][2:])-np.array(last[1]["box"][:2])) / np.mean(_geometry(last[0])[1])
        routes.append(dict(id=f"r{len(routes)+1}", source=first[1]["id"], target=last[1]["id"],
                           head=head_id, path=path, stroke_width=max(.5,round(float(edge.get("penwidth",1))*ink_scale,1)),
                           tags=["dashed"] if dashed else []))
    return nodes, heads, routes


def prepare(samples, viz_module=None):
    manifest = json.loads((STORE / "manifest.json").read_text())
    metadata = {r["id"]: r for r in manifest["pilot_sources"] + manifest["samples"]}
    n_images = n_nodes = n_heads = 0
    for row in samples:
        if row["renderer"] not in ("graphviz","diagrams"):
            continue
        meta = metadata[row["id"]]
        source = CACHE / meta["source"]
        if sha256(source.read_bytes()).hexdigest()!=meta["source_sha256"]:
            raise ValueError(f"Source hash mismatch for {source}")
        try:
            rendered = render(source, viz_module)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            print(f"No registered layout for {row['id']} ({type(exc).__name__}); review manually.")
            continue
        with Image.open(verified_image(row)) as image:
            rgba = image.convert("RGBA")
            canvas = Image.new("RGBA",rgba.size,"white"); canvas.alpha_composite(rgba)
            rgb = np.asarray(canvas.convert("RGB"))
        nodes, heads, routes = extract(rendered,rgb,pilot_nodes(row),labels_for(row))
        existing = suggestion_path(row)
        if row["renderer"] == "diagrams" and not routes and existing.exists():
            # The published Diagrams PNG often has different body styles than its
            # DOT. Preserve independently prepared raster suggestions in that case.
            saved = json.loads(existing.read_text())
            if (saved.get("image_sha256") == row["image_sha256"]
                    and "raster" in saved.get("provenance", "").lower()):
                continue
        description = ("Draft geometry from pinned DOT and native PNG. Node boxes use notebook 03 marks "
                       "or matching fill contours. Curves and head polygons are registered to node boxes "
                       "and filtered by PNG stroke-color support. Inspect every mark and add omissions.")
        write_json(suggestion_path(row), dict(image_sha256=row["image_sha256"],
                   source_sha256=meta["source_sha256"],nodes=nodes,heads=heads,routes=routes,
                   provenance=description))
        n_images += 1; n_nodes += len(nodes); n_heads += len(heads)
    print(f"Prepared unsigned DOT suggestions for {n_images} diagrams: {n_nodes} node boxes, {n_heads} head/route proposals.")
