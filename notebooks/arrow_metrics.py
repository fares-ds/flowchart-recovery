"""Match physical connectors independently of their endpoint labels, in native PNG pixels."""
from collections import defaultdict

import cv2
import networkx as nx
import numpy as np


def _assignment(weights, *, max_count=False):
    graph = nx.Graph()
    for (i, j), weight in sorted(weights.items()):
        graph.add_edge(('pred', i), ('gold', j), weight=weight)
    pairs = nx.max_weight_matching(graph, maxcardinality=max_count)
    return sorted((a[1], b[1]) if a[0] == 'pred' else (b[1], a[1]) for a, b in pairs)


def _line(route):
    points = np.asarray(route['path'], dtype=float)
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    points = points[np.r_[True, lengths > 0]]
    arc = np.r_[0., np.cumsum(lengths[lengths > 0])]
    length = float(arc[-1])
    if length == 0:
        raise ValueError('A connector must have positive length')
    # Midpoints of equal-length pieces, each at most one native pixel long.
    n = int(np.ceil(length))
    at = (np.arange(n) + 0.5) * length / n
    samples = np.rint(np.column_stack([np.interp(at, arc, axis) for axis in points.T])).astype('int32')
    return dict(points=np.rint(points).astype('int32'), samples=samples, length=length)


def _distance_image(line, margin):
    low = line['points'].min(axis=0) - margin
    high = line['points'].max(axis=0) + margin
    w, h = (high - low + 1).tolist()
    image = np.ones((h, w), dtype='uint8')
    cv2.polylines(image, [line['points'] - low], False, 0, 1)
    return low, cv2.distanceTransform(image, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def _coverage(samples, field, width):
    low, distances = field
    x, y = (samples - low).T
    inside = (x >= 0) & (x < distances.shape[1]) & (y >= 0) & (y < distances.shape[0])
    ds = distances[y[inside], x[inside]]
    return [np.count_nonzero(ds <= k * width) / len(samples) for k in (1, 2)]


def route_scores(predicted, reference):
    """Keep one assignment at both tolerances. Unmatched lengths contribute zero coverage."""
    pred = [_line(r) for r in predicted]
    gold = [_line(r) for r in reference]
    widths = [float(r['stroke_width']) for r in reference]
    margin = int(np.ceil(2 * max(widths, default=1))) + 1
    # Construct only one field at a time to bound memory on large diagonal routes.
    coverage = {}
    for i, line in enumerate(pred):
        field = _distance_image(line, margin)
        for j, target in enumerate(gold):
            recall = _coverage(target['samples'], field, widths[j])
            if recall[1] > 0:
                coverage[i, j] = {'r': recall}
    weights = {}
    for j, line in enumerate(gold):
        field = _distance_image(line, margin)
        for i, candidate in enumerate(pred):
            if (i, j) not in coverage:
                continue
            entry = coverage[i, j]
            entry['p'] = _coverage(candidate['samples'], field, widths[j])
            p, r = entry['p'][1], entry['r'][1]
            similarity = 2 * p * r / (p + r)
            if similarity >= 0.5:
                weights[i, j] = similarity
    matches = _assignment(weights)
    total_pred = sum(row['length'] for row in pred)
    total_gold = sum(row['length'] for row in gold)
    result = dict(matched=len(matches), extra=len(pred) - len(matches), missed=len(gold) - len(matches),
                  pairs=matches, similarity={j: weights[i, j] for i, j in matches}, tolerance={})
    for k in (1, 2):
        p = sum(pred[i]['length'] * coverage[i, j]['p'][k - 1] for i, j in matches) / total_pred if total_pred else 0.
        r = sum(gold[j]['length'] * coverage[i, j]['r'][k - 1] for i, j in matches) / total_gold if total_gold else 0.
        result['tolerance'][k] = dict(precision=p, recall=r, f1=2*p*r/(p+r) if p+r else 0.)
    return result


def head_scores(detected, heads):
    """One-to-one IoU >= 0.5; recall by longest native head-box side."""
    weights = {}
    for i, (x, y, u, v) in enumerate(detected):
        for j, head in enumerate(heads):
            a, b, c, d = head['box']
            overlap = max(0, min(c, u) - max(a, x)) * max(0, min(d, v) - max(b, y))
            union = (u-x)*(v-y) + (c-a)*(d-b) - overlap
            if union > 0 and overlap / union >= 0.5:
                weights[i, j] = overlap / union
    matched = {j for _, j in _assignment(weights, max_count=True)}
    sizes = defaultdict(lambda: [0, 0])
    for j, head in enumerate(heads):
        a, b, c, d = head['box']
        side = max(c-a, d-b)
        group = '<12 px' if side < 12 else '12–23 px' if side < 24 else '24+ px'
        sizes[group][0] += int(j in matched)
        sizes[group][1] += 1
    return dict(hits=len(matched), reference=len(heads), predicted=len(detected), sizes=dict(sizes))
