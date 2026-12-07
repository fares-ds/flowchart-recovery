"""Recover directed connectors from screenshot pixels and anonymous node boxes."""

from collections import defaultdict
import math

import cv2
import numpy as np
from PIL import Image

from arrow_tracing import _bridge_gaps, _dot, _unit, trace_arrows
from head_tracing import _continuations, _distance, _walk, trace_from_heads


def _triangle_head(contour, nodes, radius, shape):
    x, y, width, height = cv2.boundingRect(contour)
    span = max(width, height)
    if span < 4 or span > 40 or min(width, height) < 3:
        return None
    center = (x + (width - 1) / 2, y + (height - 1) / 2)
    nearest = min(nodes, key=lambda node: _distance(center, node["box"]))
    if _distance(center, nearest["box"]) > span + 7:
        return None
    area = cv2.contourArea(contour)
    triangle_area, triangle = cv2.minEnclosingTriangle(contour)
    if triangle_area <= 0 or (area + .25 * span) / triangle_area < .71:
        return None

    # A plausible tip points into the same node and has a base transverse
    # to that direction. Exclude acute junction fragments pointing away.
    corners = triangle.reshape(3, 2)
    box = nearest["box"]
    face = np.clip(center, box[:2], (box[2] - 1, box[3] - 1)) - center
    apex = int(np.argmax((corners - center) @ face))
    base = np.delete(corners, apex, axis=0)
    base_vector = base[1] - base[0]
    direction = corners[apex] - base.mean(axis=0)
    length = float(np.linalg.norm(direction))
    width_base = float(np.linalg.norm(base_vector))
    if not length or not width_base:
        return None
    if not .65 <= length / width_base <= 3.3:
        return None
    if abs(np.dot(direction, base_vector)) > .65 * length * width_base:
        return None
    if np.dot(direction, face) < .3 * length * np.linalg.norm(face):
        return None
    # Restore the boundary lost to erosion; a cut just behind the base
    # provides the backward walk with an isolated shaft endpoint.
    pad = int(np.ceil(radius)) + 1
    return (max(0, x - pad), max(0, y - pad),
            min(shape[1], x + width + pad), min(shape[0], y + height + pad))


def _filled_heads(image_path, nodes):
    """Locate compact triangular stroke expansions near node boundaries."""
    with Image.open(image_path) as image:
        layer = image.convert("RGBA")
        white = Image.new("RGBA", layer.size, "white")
        white.alpha_composite(layer)
        rgb = np.array(white.convert("RGB"))
    contrast = cv2.morphologyEx(rgb, cv2.MORPH_BLACKHAT, np.ones((27, 27), np.uint8))
    ink = (contrast.max(axis=2) >= 30).astype(np.uint8)
    for node in nodes:
        left, top, right, bottom = node["box"]
        ink[max(0, top - 1):bottom + 1, max(0, left - 1):right + 1] = 0

    # Eroding the ink separates a filled arrowhead from its narrow shaft. The
    # surviving core of a triangle retains its taper, even when its tip touches
    # the node outline and was clipped by the mask.
    distance = cv2.distanceTransform(ink, cv2.DIST_L2, 5)
    heads = []
    for radius in (1.9, 2.8, 3.8):
        core = (distance >= radius).astype(np.uint8)
        contours, _ = cv2.findContours(core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            head = _triangle_head(contour, nodes, radius, ink.shape)
            if head is None:
                continue
            center = ((head[0] + head[2] - 1) / 2, (head[1] + head[3] - 1) / 2)
            if not any(_distance(center, other) == 0 for other in heads):
                heads.append(head)
    return heads


def _dash_heading(start, links):
    """Look back along the shaft, across earlier gap repairs, for a stable tangent."""
    path = links[start][0].copy()
    while math.dist(start, path[-1]) < 10 and len(links.get(path[-1], ())) == 2:
        options = [s for s in links[path[-1]] if s[1] != path[-2] and s[-1] not in path]
        if not options:
            break
        path.extend(options[0][1:])
    stop = next((i for i, p in enumerate(path) if math.dist(start, p) >= 10), len(path) - 1)
    # Straighten staircase pixels but retain the first real elbow in a dash.
    local = cv2.approxPolyDP(np.asarray(path[:stop + 1], dtype=np.float32), 1.25, False)
    sample = local.reshape(-1, 2)[1] if len(local) > 1 else path[-1]
    has_gap = any(max(abs(p[0] - q[0]), abs(p[1] - q[1])) > 1 for p, q in zip(path, path[1:]))
    return _unit(sample, start), has_gap


def _dash_corner(p, forward, q, backward, limit):
    """Intersect two dashed runs that could meet at a right-angle bend."""
    if abs(_dot(forward, backward)) > .7:
        return None
    dx, dy = q[0] - p[0], q[1] - p[1]
    determinant = forward[0] * backward[1] - forward[1] * backward[0]
    step_p = (dx * backward[1] - dy * backward[0]) / determinant
    step_q = (dx * forward[1] - dy * forward[0]) / determinant
    if min(step_p, step_q) < -1 or max(0, step_p) + max(0, step_q) > limit:
        return None
    return round(p[0] + forward[0] * step_p), round(p[1] + forward[1] * step_p)


def _repair_dashes(links, ports):
    _bridge_gaps(links, ports)
    # On short diagonal dashes pixel rounding can move the endpoints sideways
    # by 1–2 pixels. A fixed angle cutoff rejects even very short, visible gaps.
    limit = 12
    ends = {p: _dash_heading(p, links) for p in links if len(links[p]) == 1}
    cells = defaultdict(list)
    for x, y in ends:
        cells[x // limit, y // limit].append((x, y))
    candidates = []
    for p, (heading, dashed) in ends.items():
        cx, cy = p[0] // limit, p[1] // limit
        for x in range(cx - 1, cx + 2):
            for y in range(cy - 1, cy + 2):
                for q in cells[x, y]:
                    if q <= p or (p in ports and q in ports):
                        continue
                    gap = math.dist(p, q)
                    if gap > limit:
                        continue
                    direction = _unit(p, q)
                    opposite, other_dashed = ends[q]
                    agreement = min(_dot(direction, heading), -_dot(direction, opposite))
                    deviation = gap * math.sqrt(max(0., 1. - agreement**2))
                    if agreement > .65 and deviation <= 2 + .15 * gap:
                        candidates.append((0, gap + deviation, p, q, [p, q]))
                    elif dashed and other_dashed:
                        corner = _dash_corner(p, heading, q, opposite, limit)
                        if corner is not None:
                            path = [p, corner, q] if corner not in (p, q) else [p, q]
                            candidates.append((1, gap, p, q, path))
    for _, _, p, q, path in sorted(candidates):
        if len(links[p]) == len(links[q]) == 1:
            links[p].append(path)
            links[q].append(path[::-1])


def _fork_continuations(path, links, visited):
    junction = path[-1]
    if len(links[junction]) != 3:
        return _continuations(path, links, visited)
    incoming = _unit(path[-min(12, len(path))], junction)
    return [s for s in links[junction] if s[1] != path[-2] and s[-1] not in visited
            and _dot(incoming, _unit(junction, s[min(11, len(s) - 1)])) >= -.35]


def _walk_from_head(first, target, head, links, ports):
    sources = _walk(first, target, head, links, ports)
    if sources:
        return sources
    # Following the straight continuation at a T can end at a second removed
    # arrowhead. Try the turning arm if the preferred route found no source.
    return _walk(first, target, head, links, ports, continuations=_fork_continuations)


def trace_connectors(image_path, nodes):
    """Map ordered node-ID pairs to source-to-target paths in native PNG pixels."""
    if not nodes:
        return {}
    predictions = trace_arrows(image_path, nodes)
    heads = _filled_heads(image_path, nodes)
    for route in trace_from_heads(image_path, nodes, heads, bridge_gaps=_repair_dashes, walk=_walk_from_head):
        pair = route["source"], route["target"]
        predictions.setdefault(pair, route["path"])
    return predictions
