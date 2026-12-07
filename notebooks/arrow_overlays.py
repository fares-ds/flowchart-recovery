"""Render diagnostic overlays in source-image coordinates for notebook 03."""

from math import atan2, cos, sin

from PIL import Image, ImageDraw

from arrow_pilot import box_chord, edge_errors


COLORS = {"correct": "#007b56", "reversed": "#8938a7", "extra": "#bf4807", "missed": "#165fc2"}


def overview(path, nodes, *, region=None, limit=(660, 460), paths=None, expected=None):
    with Image.open(path) as original:
        source = original.convert("RGBA")
    if region is None:
        region = (0, 0, *source.size)
    x0, y0, x1, y1 = region
    if not (0 <= x0 < x1 <= source.width and 0 <= y0 < y1 <= source.height):
        raise ValueError(f"Crop must lie inside the source PNG: {region}")
    crop = source.crop(region)
    scale = min(limit[0] / crop.width, limit[1] / crop.height, 2.5)
    size = tuple(max(1, round(n * scale)) for n in crop.size)
    crop = crop.resize(size, Image.Resampling.LANCZOS)
    frame = Image.new("RGB", size, "white")
    frame.paste(crop, mask=crop.getchannel("A"))
    draw = ImageDraw.Draw(frame)
    boxes = {n["id"]: n["box"] for n in nodes}

    def project(point):
        return ((point[0] - x0) * size[0] / (x1 - x0),
                (point[1] - y0) * size[1] / (y1 - y0))

    if paths is not None:
        errors = edge_errors(expected, paths)
        for kind in ("missed", "correct", "extra", "reversed"):
            for a, b in sorted(errors[kind]):
                route = box_chord(boxes[a], boxes[b]) if kind == "missed" else paths[a, b]
                points = [project(p) for p in route]
                if len(points) < 2:
                    continue
                if kind == "missed":
                    (x, y), (end_x, end_y) = points
                    dx, dy = end_x - x, end_y - y
                    length = (dx*dx + dy*dy)**0.5
                    if length < 1:
                        continue
                    for i in range(0, int(length), 9):
                        j = min(length, i + 5)
                        draw.line([(x + dx*i/length, y + dy*i/length),
                                   (x + dx*j/length, y + dy*j/length)], fill=COLORS[kind], width=2)
                else:
                    draw.line(points, fill=COLORS[kind], width=3)
                tip_x, tip_y = points[-1]
                tail = next((p for p in reversed(points[:-1])
                             if (tip_x-p[0])**2 + (tip_y-p[1])**2 >= 16), points[0])
                angle = atan2(tip_y - tail[1], tip_x - tail[0])
                wings = [(tip_x - 9*cos(angle+d), tip_y - 9*sin(angle+d)) for d in (-0.48, 0.48)]
                draw.polygon([wings[0], (tip_x, tip_y), wings[1]], fill=COLORS[kind])

    for node_id, (left, top, right, bottom) in boxes.items():
        if right <= x0 or bottom <= y0 or left >= x1 or top >= y1:
            continue
        x, y = project((left, top))
        draw.rectangle([(x, y), project((right-1, bottom-1))], outline="#344054", width=1)
        tag = (max(0, x), max(0, y - 12))
        draw.rectangle(draw.textbbox(tag, node_id, font_size=11, stroke_width=1), fill="#182735")
        draw.text(tag, node_id, fill="white", font_size=11)
    return frame


def panels(page, predictions, expected, region=None):
    methods = [("Reading order", "order"), ("Connector tracing", "trace")]
    pictures = [overview(page["image"], page["nodes"], region=region,
                         paths=predictions[key], expected=expected) for _, key in methods]
    w, h = pictures[0].size
    sheet = Image.new("RGB", (2*w + 12, h + 27), "#ebeff2")
    draw = ImageDraw.Draw(sheet)
    for i, ((title, _), picture) in enumerate(zip(methods, pictures)):
        x = i * (w + 12)
        draw.text((x + 4, 4), title, fill="#182735", font_size=15)
        sheet.paste(picture, (x, 26))
    return sheet


def pair_crop(page, edge):
    """Frame the two selected node bodies with a margin in original pixels."""
    boxes = {n["id"]: n["box"] for n in page["nodes"]}
    a, b = (boxes[n] for n in edge)
    with Image.open(page["image"]) as source:
        w, h = source.size
    return (max(0, min(a[0], b[0])-25), max(0, min(a[1], b[1])-25),
            min(w, max(a[2], b[2])+25), min(h, max(a[3], b[3])+25))
