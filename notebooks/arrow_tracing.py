"""Follow connector strokes between supplied node boxes in a flowchart PNG."""

from collections import defaultdict
from functools import lru_cache
import math

import cv2
import numpy as np
from PIL import Image


# Clockwise neighbors, starting at north. Bits encode a skeleton pixel's neighborhood.
_RING = ((0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1))
_KERNEL = np.array([[128, 1, 2], [64, 0, 4], [32, 16, 8]], dtype=np.float32)


def _thin(mask):
    """Zhang–Suen thinning keeps the centerline connected as thick strokes shrink."""
    bits = (np.arange(256)[:, None] >> np.arange(8)) & 1
    count = bits.sum(axis=1)
    single_arc = ((bits == 0) & (np.roll(bits, -1, axis=1) == 1)).sum(axis=1) == 1
    removable = (count >= 2) & (count <= 6) & single_arc
    n, e, s, w = bits[:, ::2].T
    passes = (removable & ~(n & e & s).astype(bool) & ~(e & s & w).astype(bool),
              removable & ~(n & e & w).astype(bool) & ~(n & s & w).astype(bool))
    skeleton = mask.copy()
    while True:
        changed = False
        for lut in passes:
            ring = cv2.filter2D(skeleton, -1, _KERNEL, borderType=cv2.BORDER_CONSTANT)
            remove = cv2.LUT(ring, lut.astype(np.uint8)) & skeleton
            if cv2.countNonZero(remove):
                skeleton -= remove
                changed = True
        if not changed:
            return skeleton


def _unit(a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = math.hypot(dx, dy)
    return (dx / length, dy / length) if length else (0., 0.)


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1]


def _segments(skeleton):
    """Compress degree-two runs into polylines with endpoints at breaks and junctions."""
    ring = cv2.filter2D(skeleton, -1, _KERNEL, borderType=cv2.BORDER_CONSTANT)
    steps = []
    for code in range(256):
        # For an L-shaped turn, avoid a diagonal shortcut that would form a triangle.
        steps.append([delta for i, delta in enumerate(_RING) if code & (1 << i)
                      and not (i % 2 and (code & (1 << ((i - 1) % 8)) or code & (1 << ((i + 1) % 8))))])
    degrees = cv2.LUT(ring, np.array([len(s) for s in steps], dtype=np.uint8))
    ys, xs = np.nonzero((skeleton != 0) & (degrees != 2) & (degrees != 0))
    links = defaultdict(list)
    visited = set()
    for x0, y0 in zip(xs.tolist(), ys.tolist()):
        origin = (x0, y0)
        for dx, dy in steps[ring[y0, x0]]:
            second = (x0 + dx, y0 + dy)
            if (origin, second) in visited:
                continue
            path = [origin, second]
            x, y = second
            while degrees[y, x] == 2:
                for sx, sy in steps[ring[y, x]]:
                    new = (x + sx, y + sy)
                    if new != path[-2]:
                        break
                path.append(new)
                x, y = new
            visited.add((origin, second))
            visited.add((path[-1], path[-2]))
            if origin != path[-1]:
                links[origin].append(path)
                links[path[-1]].append(path[::-1])
    return links


def _near_box(point, nodes):
    x, y = point
    best, nearest = 7.5, None
    for node in nodes:
        left, top, right, bottom = node["box"]
        distance = math.hypot(max(left - x, 0, x - right + 1), max(top - y, 0, y - bottom + 1))
        if distance < best:
            best, nearest = distance, node["id"]
    return nearest


def _bridge_gaps(links, ports):
    """Join mutually aligned dangling strokes across short dash gaps."""
    cell = 21
    ends = {p: _unit(paths[0][min(8, len(paths[0]) - 1)], p)
            for p, paths in links.items() if len(paths) == 1}
    bins = defaultdict(list)
    for p in ends:
        bins[p[0] // cell, p[1] // cell].append(p)
    candidates = []
    for p, heading in ends.items():
        col, row = p[0] // cell, p[1] // cell
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                for q in bins[col + dx, row + dy]:
                    if q <= p or (p in ports and q in ports):
                        continue
                    distance = math.dist(p, q)
                    if distance <= cell:
                        vector = _unit(p, q)
                        agreement = min(_dot(vector, heading), -_dot(vector, ends[q]))
                        if agreement > .92:
                            candidates.append((distance / agreement, p, q))
    for _, p, q in sorted(candidates):
        if len(links[p]) == len(links[q]) == 1:
            links[p].append([p, q])
            links[q].append([q, p])


def _follow(start, first, links, ports):
    """Continue through a junction along the most consistent outgoing tangent."""
    path = first.copy()
    seen = {start}
    while True:
        end = path[-1]
        if end in seen:
            return None
        if end in ports and ports[end] != ports[start]:
            return path
        seen.add(end)
        options = [p for p in links[end] if p[1] != path[-2] and p[-1] not in seen]
        if not options:
            return None
        if len(options) > 1:
            inward = _unit(path[-min(len(path), 11)], end)
            scored = sorted(((_dot(inward, _unit(end, p[min(len(p) - 1, 10)])), p)
                             for p in options), reverse=True)
            if scored[0][0] < .20 or scored[0][0] - scored[1][0] < .08:
                return None
            next_path = scored[0][1]
        else:
            next_path = options[0]
        path.extend(next_path[1:])


@lru_cache(maxsize=1)
def _head_templates():
    """Two sloping wings and clear space behind their shoulders, at native pixel scales."""
    kernels = []
    for length, radius in ((6, 3), (9, 4), (10, 6), (13, 5), (15, 8), (19, 7), (22, 10)):
        center = radius + 3
        wings = np.zeros((2 * center + 1, length + 7), np.float32)
        empty = np.zeros_like(wings)
        for col in range(max(2, length // 3), length + 1):
            spread = int(round(radius * col / length))
            for sign in (-1, 1):
                wings[center + sign * spread, col] = 1
                empty[center + sign * (spread + 3), col] = .5
        for col in range(length + 3, length + 7):
            for offset in range(max(2, radius // 2), radius + 1):
                empty[center + offset, col] = empty[center - offset, col] = 1
        kernels.append((wings / wings.sum(), empty / empty.sum(), center))
    return kernels


def _head_score(mask, rgb, path):
    # Estimate the shaft direction just behind the head, then sample parallel to it.
    points = np.array(path[:55], dtype=float)
    distance = np.r_[0., np.cumsum(np.hypot(*np.diff(points, axis=0).T))]
    if distance[-1] < 10:
        return 0.
    shaft = np.arange(0., min(42., distance[-1]) + 1.)
    coords = np.column_stack([np.interp(shaft, distance, points[:, k]) for k in (0, 1)])
    near = min(13, len(coords) // 3)
    far = min(near + 14, len(coords) - 1)
    ux, uy = _unit(coords[near], coords[far])
    pivot = coords[near] - near * np.array([ux, uy])
    along, across = np.meshgrid(np.arange(-22, 48), np.arange(-17, 18))
    x = np.clip(np.rint(pivot[0] + along * ux - across * uy).astype(int), 0, mask.shape[1] - 1)
    y = np.clip(np.rint(pivot[1] + along * uy + across * ux).astype(int), 0, mask.shape[0] - 1)
    ink = mask[y, x].copy()
    # Following the shaft color suppresses text and node borders in a different ink.
    shaft_ink = ink[16:19, 22 + near:22 + far].astype(bool)
    pixels = rgb[y, x].astype(np.int16)
    colors = pixels[16:19, 22 + near:22 + far][shaft_ink]
    if len(colors):
        color = np.median(colors, axis=0)
        ink[np.max(np.abs(pixels - color), axis=2) > 74] = 0
    tolerant = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))).astype(np.float32)
    raw = ink.astype(np.float32)
    score = 0.
    for wings, empty, center in _head_templates():
        matches = cv2.matchTemplate(tolerant, wings, cv2.TM_CCORR) - cv2.matchTemplate(raw, empty, cv2.TM_CCORR)
        # Only consider heads near the actual port, within three pixels of the shaft axis.
        local = matches[17 - center - 3:17 - center + 4, 4:28]
        score = max(score, float(local.max()))
    return score


def trace_arrows(image_path, nodes):
    """Return directed node-ID pairs mapped to their source-to-target paths in PNG pixels.

    Uses only the diagram pixels and the supplied bounding boxes. Ambiguous junctions
    and paths without a distinguishable arrowhead do not produce a directed edge.
    """
    with Image.open(image_path) as original:
        layer = original.convert("RGBA")
        canvas = Image.new("RGBA", layer.size, "white")
        canvas.alpha_composite(layer)
        rgb = np.array(canvas.convert("RGB"))

    # Local contrast also preserves lines drawn over tinted group backgrounds.
    contrast = cv2.morphologyEx(rgb, cv2.MORPH_BLACKHAT, np.ones((27, 27), np.uint8))
    ink = (contrast.max(axis=2) >= 10).astype(np.uint8)
    exposed = ink.copy()
    for node in nodes:
        x0, y0, x1, y1 = node["box"]
        exposed[max(0, y0 - 1):y1 + 1, max(0, x0 - 1):x1 + 1] = 0
    links = _segments(_thin(exposed))
    ports = {p: node_id for p in links if (node_id := _near_box(p, nodes)) is not None}
    _bridge_gaps(links, ports)

    predictions = {}
    confidence = {}
    for p, node_id in ports.items():
        for first in links[p]:
            path = _follow(p, first, links, ports)
            if path is None or len(path) < 8:
                continue
            other = ports[path[-1]]
            start_score = _head_score(ink, rgb, path)
            end_score = _head_score(ink, rgb, path[::-1])
            strength = max(start_score, end_score)
            if strength < .77 or abs(start_score - end_score) < .11:
                continue
            if start_score > end_score:
                pair, directed = (other, node_id), path[::-1]
            else:
                pair, directed = (node_id, other), path
            if strength > confidence.get(pair, 0):
                confidence[pair] = strength
                predictions[pair] = directed
    return predictions
