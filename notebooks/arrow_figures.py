"""Display individual registered reference and predicted paths at a common scale."""
from PIL import Image, ImageDraw

from arrow_experiment import _json, _record_path, _review, samples
from flowgen_study import STUDY


def evidence_panels(image, panels, region, *, boxes_by_title=None):
    """Show the same crop and scale in each panel, with optional detector boxes."""
    x, y, u, v = region
    scale = min(420 / (u-x), 320 / (v-y), 2.0)
    size = max(1, round((u-x)*scale)), max(1, round((v-y)*scale))
    sheet = Image.new('RGB', (len(panels) * (size[0]+6), size[1]+30), '#f2f3f5')
    draw = ImageDraw.Draw(sheet)
    with Image.open(image) as original:
        tile = original.convert('RGBA').crop(region)
    for i, (title, lines, color) in enumerate(panels):
        frame = Image.new('RGB', tile.size, 'white')
        frame.paste(tile, mask=tile.getchannel('A'))
        frame = frame.resize(size, Image.Resampling.LANCZOS)
        pen = ImageDraw.Draw(frame)
        for a, b, c, d in (boxes_by_title or {}).get(title, []):
            if c > x and a < u and d > y and b < v:
                pen.rectangle(((a-x)*size[0]/(u-x), (b-y)*size[1]/(v-y),
                               (c-x)*size[0]/(u-x), (d-y)*size[1]/(v-y)), outline=color, width=2)
        for points in lines:
            coords = [((a-x)*size[0]/(u-x), (b-y)*size[1]/(v-y)) for a,b in points]
            pen.line(coords, fill=color, width=3)
            a, b = coords[-1]
            pen.ellipse((a-3, b-3, a+3, b+3), fill=color)
        left = i * (size[0]+6)
        draw.text((left, 4), title, fill='#17222d')
        sheet.paste(frame, (left, 25))
    return sheet


def route_example(study, kind, method):
    """Find the lowest-overlap routed example of a tag, or a miss if no route was matched."""
    records = {s['id']: s for s in samples(study['split'])}
    best = None
    for row in study['rows']:
        if method not in row['geometry']:
            continue
        sample = records[row['id']]
        review = _review(sample)
        gold = review['routes']
        pred = _json(_record_path(sample))['methods'][method]['routes']
        geometry = row['geometry'][method]
        pairs = {j: i for i, j in geometry['pairs']}
        for j, target in enumerate(gold):
            candidate = pred[pairs[j]] if j in pairs else None
            reverse = (target['target'], target['source'])
            if kind == 'reversed' and (not candidate or target['source'] == target['target']
                                       or (candidate['source'], candidate['target']) != reverse):
                continue
            if kind == 'missed' and candidate is not None:
                continue
            if kind not in ('reversed', 'missed') and kind not in target.get('tags', []):
                continue
            rank = (candidate is None, geometry['similarity'].get(j, 0.), row['id'], target['id'])
            if best is None or rank < best[0]:
                best = (rank, sample, review, target, candidate)
    if best is None:
        return None
    _, sample, review, target, candidate = best
    centerline = target['path']
    points = centerline + (candidate['path'] if candidate else [])
    xs, ys = zip(*points)
    region = (max(0, int(min(xs))-22), max(0, int(min(ys))-22),
              min(review['width'], int(max(xs))+23), min(review['height'], int(max(ys))+23))
    image = evidence_panels(STUDY / 'cache' / sample['image'], [
        ('Original', [], '#333333'), ('Reviewed route', [centerline], '#1268c4'),
        (f'{method} predicted route' if candidate else f'{method} missed route',
         [candidate['path']] if candidate else [], '#c24717')], region)
    return sample['id'], target['id'], image
