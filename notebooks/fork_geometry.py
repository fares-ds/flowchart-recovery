"""Filter connector enclosures from pixel-detected node boxes before masking shafts."""

import cv2
import numpy as np
from PIL import Image

from screenshot_geometry import detect_geometry


def _buried_corners(box, nodes):
    """Find apparent corners well inside a smaller node, ignoring touches at its rim."""
    left, top, right, bottom = box
    area = (right - left) * (bottom - top)
    for node in nodes:
        x, y, u, v = node['box']
        w, h = u - x, v - y
        if w * h >= area:
            continue
        for cx, dx in ((left, 1), (right - 1, -1)):
            for cy, dy in ((top, 1), (bottom - 1, -1)):
                if x + w/6 < cx < u - w/6 and y + h/6 < cy < v - h/6:
                    yield node, cx, cy, dx, dy


def _has_corner(gradient, other, cx, cy, dx, dy):
    """Check for two continuous border strokes leading inward from an apparent corner."""
    x, y, u, v = other['box']
    # Stop before reaching the other node's own outline. A 5-pixel band allows
    # for antialiasing and the 2-pixel expansion used by the original detector.
    last_x = (u - 4 - cx) if dx == 1 else (cx - x - 3)
    last_y = (v - 4 - cy) if dy == 1 else (cy - y - 3)
    if min(last_x, last_y) < 5:
        return True
    xs = cx + dx * np.arange(2, last_x + 1)
    ys = cy + dy * np.arange(2, last_y + 1)
    horizontal = gradient[cy-2:cy+3, xs].any(axis=0).mean()
    vertical = gradient[ys, cx-2:cx+3].any(axis=1).mean()
    return min(horizontal, vertical) >= .65


def detect_fork_geometry(image_path):
    """Return the original automatic detections with unsupported fork enclosures removed."""
    original = detect_geometry(image_path)
    nodes = original['nodes']
    suspects = []
    for node in nodes:
        if node['kind'] == 'process':
            corners = list(_buried_corners(node['box'], nodes))
            if len({neighbor['id'] for neighbor, *_ in corners}) >= 2:
                suspects.append((node, corners))
    if not suspects:
        return original

    with Image.open(image_path) as image:
        rgba = image.convert('RGBA')
        white = Image.new('RGBA', rgba.size, 'white')
        white.alpha_composite(rgba)
        rgb = np.asarray(white.convert('RGB'))
    gradient = cv2.morphologyEx(rgb, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).max(axis=2) > 18

    rejected = set()
    for node, corners in suspects:
        left, top, right, bottom = node['box']
        sx, sy = (right - left) // 4, (bottom - top) // 4
        # Keep a shape that has label or drawing evidence near its center.
        if np.count_nonzero(gradient[top+sy:bottom-sy, left+sx:right-sx]) >= 12:
            continue
        unsupported = {other['id'] for other, cx, cy, dx, dy in corners
                       if not _has_corner(gradient, other, cx, cy, dx, dy)}
        if len(unsupported) >= 2:
            rejected.add(node['id'])
    return dict(original, nodes=[node for node in nodes if node['id'] not in rejected])
