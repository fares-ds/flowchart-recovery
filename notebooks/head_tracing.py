"""Trace connector shafts backward from supplied arrowhead boxes in native PNG pixels."""

import math
from collections import deque

import cv2
import numpy as np
from PIL import Image

from arrow_tracing import _bridge_gaps, _dot, _near_box, _segments, _thin, _unit


def _distance(point, box):
    x, y = point
    left, top, right, bottom = box
    return math.hypot(max(left - x, 0, x - right + 1), max(top - y, 0, y - bottom + 1))


def _head_box(box, size):
    x0, y0, x1, y1 = box
    width, height = size
    clipped = (max(0, math.floor(x0)), max(0, math.floor(y0)),
               min(width, math.ceil(x1)), min(height, math.ceil(y1)))
    if clipped[0] >= clipped[2] or clipped[1] >= clipped[3]:
        raise ValueError(f"Empty arrowhead box after clipping to the image: {box}")
    return clipped


def _shaft_seed(box, ends, links, nodes):
    """Find a cut shaft whose direction leads away from the nearby target node."""
    x0, y0, x1, y1 = box
    center = ((x0 + x1 - 1) / 2, (y0 + y1 - 1) / 2)
    target = min(nodes, key=lambda node: _distance(center, node["box"]))
    if _distance(center, target["box"]) > math.hypot(x1 - x0, y1 - y0) / 2 + 10:
        return None
    left, top, right, bottom = target["box"]
    outward = _unit(((left + right) / 2, (top + bottom) / 2), center)
    candidates = []
    for p in ends:
        gap = _distance(p, box)
        if gap > 7:
            continue
        first = links[p][0]
        direction = _unit(p, first[min(10, len(first) - 1)])
        agreement = _dot(_unit(center, p), direction)
        facing = _dot(direction, outward)
        if agreement >= 0 and facing > -.45:
            candidates.append((agreement + .6 * facing - .12 * gap, p, first))
    if not candidates:
        return None
    _, start, first = max(candidates)
    # Estimate the apex on the forward side of the head using only its box and
    # the shaft's tangent. The point is used for the overlay and route score.
    dx, dy = _unit(start, first[min(10, len(first) - 1)])
    step = min(((x1 - x0 - 1) / 2) / abs(dx) if dx else math.inf,
               ((y1 - y0 - 1) / 2) / abs(dy) if dy else math.inf)
    apex = (round(center[0] - dx * step), round(center[1] - dy * step))
    return target["id"], apex, first


def _continuations(path, links, visited):
    end = path[-1]
    options = [segment for segment in links[end] if segment[1] != path[-2]
               and segment[-1] not in visited]
    if len(options) <= 1:
        return options
    incoming = _unit(path[-min(12, len(path))], end)
    ranked = sorted(((_dot(incoming, _unit(end, s[min(11, len(s) - 1)])), s)
                     for s in options), reverse=True)
    # Walk straight through a crossing. A T or Y reached from its stem has two
    # plausible arms; follow both so sources can share a physical arrowhead.
    if len(links[end]) >= 4 or ranked[0][0] - ranked[1][0] > .50:
        return [ranked[0][1]] if ranked[0][0] > -.35 else []
    return [s for agreement, s in ranked if agreement >= -.35]


def _walk(first, target, head, links, ports, continuations=_continuations):
    """Breadth-first junction traversal with bounded work on dense text clutter."""
    queue = deque([(first, {first[0]})])
    by_source = {}
    # Visit each directed arrival once. Alternate incoming tangents at a crossing
    # can legitimately continue toward different nodes.
    arrivals = set()
    while queue and len(arrivals) < 4096:
        path, visited = queue.popleft()
        end = path[-1]
        arrival = (path[-2], end)
        if arrival in arrivals or end in visited:
            continue
        arrivals.add(arrival)
        source = ports.get(end)
        # A return to the target through a different port can be a self-loop.
        far_port = _distance(end, head) > max(12, head[2] - head[0], head[3] - head[1])
        if source is not None and (source != target or far_port):
            previous = by_source.get(source)
            if previous is None or len(path) < len(previous):
                by_source[source] = path
            continue
        visited = visited | {end}
        for segment in continuations(path, links, visited):
            queue.append((path + segment[1:], visited))
    return by_source


def trace_from_heads(image_path, nodes, head_boxes, *, bridge_gaps=_bridge_gaps, walk=_walk):
    """Return source, target and shaft path for each supported directed route.

    Nodes contain only an ID and a half-open xyxy body box. Each human or
    detector head uses the same half-open xyxy format. Distinct heads can
    yield parallel connectors; one head can lead back to multiple sources.
    """
    if not nodes or not head_boxes:
        return []
    with Image.open(image_path) as original:
        rgba = original.convert("RGBA")
        white = Image.new("RGBA", rgba.size, "white")
        white.alpha_composite(rgba)
        rgb = np.array(white.convert("RGB"))
        heads = [_head_box(box, rgba.size) for box in head_boxes]
    contrast = cv2.morphologyEx(rgb, cv2.MORPH_BLACKHAT, np.ones((27, 27), np.uint8))
    ink = (contrast.max(axis=2) >= 10).astype(np.uint8)
    for node in nodes:
        x0, y0, x1, y1 = node["box"]
        ink[max(0, y0 - 1):y1 + 1, max(0, x0 - 1):x1 + 1] = 0
    for x0, y0, x1, y1 in heads:
        ink[y0:y1, x0:x1] = 0
    links = _segments(_thin(ink))
    ports = {p: node_id for p in links if (node_id := _near_box(p, nodes)) is not None}
    # Preserve dangling shaft ends adjacent to a removed head during gap repair.
    ends = [p for p, paths in links.items() if len(paths) == 1]
    head_ends = {p for p in ends if any(_distance(p, box) <= 3 for box in heads)}
    bridge_gaps({p: segments for p, segments in links.items() if p not in head_ends}, ports)
    ends = [p for p in ends if len(links[p]) == 1]
    records = []
    for head in heads:
        seed = _shaft_seed(head, ends, links, nodes)
        if seed is None:
            continue
        target, apex, first = seed
        for source, backward in walk(first, target, head, links, ports).items():
            records.append(dict(source=source, target=target, path=backward[::-1] + [apex]))
    return records
