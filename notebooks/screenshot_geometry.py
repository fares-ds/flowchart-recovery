"""Find enclosed node bodies in an arbitrary diagram using only its pixels."""
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image


@dataclass
class Region:
    box: tuple
    kind: str
    interior_detail: bool

    @property
    def area(self):
        x, y, u, v = self.box
        return (u-x)*(v-y)


def _intersection(a, b):
    return max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))


def _candidate(contour, gradient):
    height, width = gradient.shape
    x, y, w, h = cv2.boundingRect(contour)
    if w < 22 or h < 12 or w*h < 480 or not 0.24 <= w/h <= 25 or (w >= width-2 and h >= height-2):
        return None
    area = cv2.contourArea(contour)
    if area < 0.40*w*h or area < 0.87*cv2.contourArea(cv2.convexHull(contour)):
        return None
    polygon = cv2.approxPolyDP(contour, .012*cv2.arcLength(contour, closed=True), True)
    if not 4 <= len(polygon) <= 16:
        return None

    # Inspect inside the shape, excluding its own boundary. Empty character
    # counters (holes in 'O', 'B', etc.) usually contain no further detail.
    local = np.zeros((h, w), np.uint8)
    cv2.drawContours(local, [contour - [x,y]], -1, 255, cv2.FILLED)
    inner = cv2.erode(local, np.ones((5,5), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    detail = np.count_nonzero((inner != 0) & (gradient[y:y+h,x:x+w] > 18)) >= 12

    kind = 'process'
    if len(polygon) == 4:
        vertices = (polygon[:,0,:] - [x,y]) / [max(1,w-1),max(1,h-1)]
        tips = np.array([[0,.5],[.5,0],[1,.5],[.5,1]])
        if all(np.linalg.norm(vertices-tip, axis=1).min() < .22 for tip in tips):
            kind = 'decision'
    box = (max(0,x-2), max(0,y-2), min(width,x+w+2), min(height,y+h+2))
    return Region(box, kind, detail)


def _node_bodies(regions):
    # Flat fills, thick outlines, and their interiors can outline the same node.
    distinct = []
    for region in sorted(regions, key=lambda r: (r.interior_detail, r.area), reverse=True):
        for other in distinct:
            overlap = _intersection(region.box, other.box)
            if overlap >= .78*(region.area+other.area-overlap):
                break
        else:
            distinct.append(region)

    bodies = []
    for region in distinct:
        containers = [r for r in distinct if r.area > 1.4*region.area and
                      _intersection(r.box, region.box) >= .95*region.area]
        if containers and not region.interior_detail:
            continue
        # Frames around several labeled shapes represent groups.
        if any(r.interior_detail and region.area > 1.6*r.area and
               _intersection(r.box, region.box) >= .95*r.area for r in distinct):
            continue
        bodies.append(region)
    return sorted(bodies, key=lambda r: (r.box[1],r.box[0],r.box[3],r.box[2]))


def _filled_regions(rgb, gradient):
    # Sample exact, repeated fill colors cheaply even on a wide vector rendering.
    step = max(1, int(np.ceil(np.sqrt(gradient.size / 150_000))))
    pixels = rgb[::step, ::step].astype(np.uint32)
    codes = (pixels[:,:,0] << 16) | (pixels[:,:,1] << 8) | pixels[:,:,2]
    colors, counts = np.unique(codes, return_counts=True)
    order = np.argsort(-counts)
    for index in order[1:17]:  # The dominant swatch is normally the canvas.
        if counts[index] < 24:
            break
        value = int(colors[index])
        color = (value >> 16, (value >> 8) & 255, value & 255)
        mask = cv2.inRange(rgb, color, color)
        outlines, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in outlines:
            x, y, w, h = cv2.boundingRect(contour)
            if w < 22 or h < 12 or cv2.countNonZero(mask[y:y+h, x:x+w]) < .28*w*h:
                continue
            region = _candidate(contour, gradient)
            if region is not None:
                yield region


def detect_geometry(image_path):
    with Image.open(image_path) as original:
        rgba = original.convert('RGBA')
        white = Image.new('RGBA', rgba.size, 'white')
        white.alpha_composite(rgba)
        rgb = np.asarray(white.convert('RGB'))
    # Channel-wise contrast retains colored outlines even at similar luminances.
    gradient = cv2.morphologyEx(rgb, cv2.MORPH_GRADIENT, np.ones((3,3), np.uint8)).max(axis=2)
    flat = (gradient < 10).astype(np.uint8)
    contours, hierarchy = cv2.findContours(flat, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    regions = list(_filled_regions(rgb, gradient))
    if hierarchy is not None:
        for contour, links in zip(contours, hierarchy[0]):
            if links[3] == -1:
                region = _candidate(contour, gradient)
                if region is not None:
                    regions.append(region)
    nodes = [dict(id=f'n{i}', box=list(r.box), kind=r.kind)
             for i, r in enumerate(_node_bodies(regions), 1)]
    return {'nodes': nodes, 'heads': []}
