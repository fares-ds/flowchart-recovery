"""Trace unexplained arrowheads through matching ink in native screenshot coordinates."""
from collections import Counter, defaultdict
from heapq import heappop, heappush
from math import dist

import cv2
import numpy as np
from PIL import Image

from arrow_tracing import _dot, _segments, _thin, _unit
from connector_tracing import _filled_heads, trace_connectors
from head_tracing import _distance


def _head_color(rgb, head):
    x, y, u, v = head
    pixels = rgb[y:v, x:u].reshape(-1, 3)
    dark = pixels[pixels.min(axis=1) < 190]
    if len(dark) < 3:
        return None
    return Counter(map(tuple, dark.tolist())).most_common(1)[0][0]


def _ink_mask(rgb, color, nodes):
    # Antialiasing blends the stroke toward white. Project each pixel onto that
    # color line so a pale yellow dash survives but neighboring black text does not.
    direction = 255 - np.asarray(color, dtype=np.float32)
    weights = direction / np.dot(direction, direction)
    mask = np.empty(rgb.shape[:2], dtype=np.uint8)
    rows = max(1, 250_000 // rgb.shape[1])
    for y in range(0, rgb.shape[0], rows):
        ink = 255 - rgb[y:y + rows].astype(np.float32)
        strength = np.einsum('ijk,k->ij', ink, weights)
        error = np.max(np.abs(ink - strength[:, :, None] * direction), axis=2)
        mask[y:y + rows] = (strength > .20) & (strength < 1.25) & (error < 23)
    for node in nodes:
        x, y, u, v = node['box']
        mask[max(0, y - 1):v + 1, max(0, x - 1):u + 1] = 0
    return mask


def _box_distances(points, box):
    x, y, u, v = box
    dx = np.maximum(0, np.maximum(x - points[:, 0], points[:, 0] - u + 1))
    dy = np.maximum(0, np.maximum(y - points[:, 1], points[:, 1] - v + 1))
    return np.hypot(dx, dy)


def _contacts(ink, nodes):
    """Nearest actual ink pixel beside each box. 'ink' is in screenshot coordinates."""
    contacts = {}
    for node in nodes:
        distances = _box_distances(ink, node['box'])
        idx = distances.argmin()
        if distances[idx] <= 7:
            contacts[node['id']] = tuple(ink[idx].tolist())
    return contacts


def _choose_turn(path, options):
    if len(options) < 2:
        return options
    end = path[-1]
    incoming = _unit(path[-min(len(path), 10)], end)
    ranked = sorted(((_dot(incoming, _unit(end, s[min(len(s) - 1, 9)])), s)
                     for s in options), reverse=True)
    # At a crossing, continue straight only when another branch is clearly worse.
    if ranked[0][0] >= .70 and ranked[0][0] - ranked[1][0] >= .22:
        return [ranked[0][1]]
    return []


def _centerline(graph, start, ports, strict):
    """Walk from a head toward a source along segments of the thinned layer."""
    if strict:
        path, seen = [], {start}
        end = start
        while end not in ports:
            if len(seen) > 4096:
                return None
            options = [s for s in graph[end] if s[-1] not in seen]
            options = _choose_turn(path, options) if path else options
            if len(options) != 1:
                return None
            segment = options[0]
            path.extend(segment[1:] if path else segment)
            end = segment[-1]
            seen.add(end)
        return ports[end], path

    # For the color-only comparator, extract a shortest centerline between
    # the two contacts. Parent segments avoid copying a path at every pixel.
    previous, lengths = {}, {start: 0}
    queue = [(0, start)]
    while queue:
        if len(lengths) > 4096:
            return None
        length, end = heappop(queue)
        if length != lengths[end]:
            continue
        if end in ports:
            source = ports[end]
            segments = []
            while end != start:
                segment = previous[end]
                segments.append(segment)
                end = segment[0]
            path = [start]
            for segment in reversed(segments):
                path.extend(segment[1:])
            return source, path
        for segment in graph[end]:
            nxt = segment[-1]
            steps = length + len(segment) - 1
            if steps < lengths.get(nxt, float('inf')):
                lengths[nxt], previous[nxt] = steps, segment
                heappush(queue, (steps, nxt))
    return None


def _raster_path(points):
    """Sample a polyline at unit pixel spacing, including short joins to the tips."""
    line = np.asarray(points, dtype=float)
    distances = np.r_[0., np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
    samples = np.arange(0, distances[-1] + .5)
    return np.rint(np.column_stack([np.interp(samples, distances, line[:, axis])
                                    for axis in (0, 1)])).astype(int)


def _consistent_gaps(points, supported, diameter):
    """Check successive dash spacing and the stroke tangent on either side of each gap."""
    edges = np.diff(np.r_[False, ~supported, False].astype(np.int8))
    gaps = list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))
    for i, (a, b) in enumerate(gaps):
        gap = b - a
        if gap < 3:  # A raster staircase can briefly fall beside a one-pixel stroke.
            continue
        nearby = gaps[max(0, i - 3):i] + gaps[i + 1:i + 4]
        neighbors = [v - u for u, v in nearby if v - u >= 3]
        limit = diameter + 2
        if neighbors:
            limit = min(limit, 1.6 * np.median(neighbors) + 3)
        if gap > limit or a == 0 or b == len(points):
            return False
        before = np.flatnonzero(supported[max(0, a - 9):a]) + max(0, a - 9)
        after = np.flatnonzero(supported[b:b + 9]) + b
        heading = _unit(points[a - 1], points[b])
        for first, last in [(points[before[0]], points[a - 1]), (points[b], points[after[-1]])]:
            if dist(first, last) < 2 or _dot(_unit(first, last), heading) < .70:
                return False
    return True


def _component(mask, labels, stats, component, nodes, diameter):
    x0, y0, width, height, _ = stats[component]
    region = np.s_[y0:y0 + height, x0:x0 + width]
    member = (labels[region] == component).astype(np.uint8)
    stroke = mask[region] & member
    if cv2.countNonZero(stroke) > 250_000:
        return None  # Bound pixel and segment storage on large textured regions.
    # Skip broad filled regions joined to a shaft. A solid square wider than
    # two head widths cannot represent a thin connector and thins very slowly.
    side = 3 * diameter + 1
    thick = cv2.erode(member, np.ones((side, side), np.uint8),
                      borderType=cv2.BORDER_CONSTANT, borderValue=0)
    if cv2.countNonZero(thick):
        return None
    ys, xs = np.nonzero(stroke)
    ink = np.column_stack([xs + x0, ys + y0])
    contacts = _contacts(ink, nodes)
    if len(contacts) < 2:
        return None
    # Pad before thinning so components touching an image boundary are safe.
    graph = _segments(_thin(np.pad(member, 1)))
    if not graph:
        return None
    support = cv2.dilate(stroke, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)))
    return (x0, y0), ink, contacts, graph, support


def _passes_through_source(samples, source_box, mask, heads):
    """Reject apparent sources (often caption boxes) interrupting one continuous shaft."""
    direction = np.asarray(_unit(samples[min(len(samples) - 1, 12)], samples[0]))
    origin = samples[0]
    # Intersect the backward ray with the far side of the proposed source.
    enter, leave = 0., float('inf')
    for value, step, low, high in zip(origin, direction, source_box[:2], source_box[2:]):
        if abs(step) < .01:
            if not low <= value <= high:
                return False
            continue
        near, far = sorted(((low - value) / step, (high - value) / step))
        enter, leave = max(enter, near), min(leave, far)
    if enter >= leave or not np.isfinite(leave):
        return False
    far_port = origin + leave * direction
    if any(_distance(far_port, h) <= 12 for h in heads):
        return False  # A second arrow points into this node on its opposite side.
    forward = np.arange(2, 15)[:, None] * direction
    # Count distinct along-shaft positions with color support, allowing one pixel
    # of lateral raster error. A single outline perpendicular to the ray is too short.
    normal = np.array([-direction[1], direction[0]])
    points = np.rint(far_port + forward[:, None, :] + np.arange(-1, 2)[:, None] * normal).astype(int)
    xs, ys = points[:, :, 0], points[:, :, 1]
    height, width = mask.shape
    inside = (0 <= xs) & (xs < width) & (0 <= ys) & (ys < height)
    hits = np.zeros(inside.shape, dtype=bool)
    hits[inside] = mask[ys[inside], xs[inside]] != 0
    return np.count_nonzero(hits.any(axis=1)) >= 4


def _from_head(layer, head, target, boxes, diameter, mask, heads, modes):
    (x0, y0), ink, contacts, graph, support = layer
    contacts = {k: p for k, p in contacts.items() if k != target}
    if not contacts:
        return {}
    x, y, u, v = head
    offset = np.array([x0 - 1, y0 - 1])
    vertices = np.array(list(graph))
    coords = vertices + offset
    head_pixels = ink[(ink[:, 0] >= x) & (ink[:, 0] < u) & (ink[:, 1] >= y) & (ink[:, 1] < v)]
    tip = head_pixels[_box_distances(head_pixels, boxes[target]).argmin()]
    head_distances = _box_distances(coords, head)
    start = tuple(vertices[np.argmin(head_distances + .01 * np.hypot(*(coords - tip).T))])
    ports = {}
    for source, contact in contacts.items():
        distance = np.hypot(*(coords - contact).T)
        idx = distance.argmin()
        vertex = tuple(vertices[idx])
        if distance[idx] < diameter + 4 and vertex != start:
            if vertex in ports:
                return {}
            ports[vertex] = source
    if not ports or head_distances.min() > diameter:
        return {}
    variants = {}
    for strict in modes:
        if not strict and len(contacts) != 1:
            continue
        route = _centerline(graph, start, ports, strict)
        if not route:
            continue
        source, backward = route
        points = np.vstack([contacts[source], np.asarray(backward[::-1]) + offset, tip]).astype(np.int32)
        if strict:
            samples = _raster_path(points)
            supported = support[samples[:, 1] - y0, samples[:, 0] - x0] != 0
            if not _consistent_gaps(samples, supported, diameter) or _passes_through_source(
                samples, boxes[source], mask, heads
            ):
                continue
        compact = cv2.approxPolyDP(points, .65, False).reshape(-1, 2)
        variants[strict] = ((source, target), compact.tolist())
    return variants


def _compare(image_path, nodes, baseline, modes):
    if baseline is None:
        baseline = trace_connectors(image_path, nodes)
    variants = {'baseline': baseline, 'color': baseline.copy(), 'strict': baseline.copy()}
    if len(nodes) < 2:
        return variants
    heads = _filled_heads(image_path, nodes)
    if not heads:
        return variants
    with Image.open(image_path) as original:
        layer = original.convert('RGBA')
        canvas = Image.new('RGBA', layer.size, 'white')
        canvas.alpha_composite(layer)
        rgb = np.asarray(canvas.convert('RGB'))
    boxes = {n['id']: n['box'] for n in nodes}
    swatches = defaultdict(list)
    for head in heads:
        x, y, u, v = head
        center = ((x + u - 1) / 2, (y + v - 1) / 2)
        target = min(nodes, key=lambda n: _distance(center, n['box']))['id']
        # Retain existing routes; only unexplained physical heads can add an arrow.
        if any(b == target and _distance(path[-1], head) <= 4 for (_, b), path in baseline.items()):
            continue
        color = _head_color(rgb, head)
        if color is not None:
            swatches[color].append((head, target))
    for color, grouped in swatches.items():
        mask = _ink_mask(rgb, color, nodes)
        spans = [max(u - x, v - y) for (x, y, u, v), _ in grouped]
        diameter = max(3, min(17, round(float(np.median(spans)) * .65))) | 1
        expanded = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter)))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(expanded)
        components = defaultdict(list)
        for head, target in grouped:
            x, y, u, v = head
            ids = labels[y:v, x:u][mask[y:v, x:u] != 0]
            if len(ids):
                components[Counter(ids.tolist()).most_common(1)[0][0]].append((head, target))
        for component, attached in components.items():
            layer = _component(mask, labels, stats, component, nodes, diameter)
            if layer is None:
                continue
            for head, target in attached:
                proposals = _from_head(layer, head, target, boxes, diameter, mask, heads, modes)
                for strict, (pair, path) in proposals.items():
                    variants['strict' if strict else 'color'].setdefault(pair, path)
    return variants


def compare_tracers(image_path, nodes, baseline=None):
    """Return baseline, color-only and direction-checked source→target pixel polylines."""
    return _compare(image_path, nodes, baseline, (False, True))


def trace_color_connectors(image_path, nodes, baseline=None):
    """Production entry point for the direction-checked fallback."""
    return _compare(image_path, nodes, baseline, (True,))['strict']
