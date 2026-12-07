"""Compare three screenshot-only tracers on the original graphviz_361.png."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from arrow_detector.detect import publish
from arrow_experiment import _compact
from crop_ocr_study import evaluate_labels, reference_graph
from flowgen_study import normalize, read_triples
from fork_geometry import detect_fork_geometry
from live_ocr import MODEL, REVISION


ROOT = Path(__file__).resolve().parents[1]
IMAGE = ROOT / 'data' / 'flowgen-dev' / 'graphviz_361.png'
DATA = ROOT / 'data' / 'connector-study'
TITLES = {'baseline': 'Current tracer', 'color': 'Color and gap bridging', 'strict': 'Color and direction checks'}


def evaluate(nodes):
    from color_connector_tracing import compare_tracers

    boxes = [dict(id=n['id'], box=n['box']) for n in nodes]
    predictions = compare_tracers(IMAGE, boxes)
    texts = {n['id']: n['ocr_text'] for n in nodes}
    # The reference is opened after all methods have returned their predictions.
    reference_file = IMAGE.with_suffix('.txt')
    triples = read_triples(reference_file)
    reference = reference_graph(triples)
    original_labels = {normalize(t): t for a, rel, b in triples if rel != 'partOf' for t in (a, b)}
    gold = set(map(tuple, reference['edges']))
    names = {}
    # Follow the study scorer's rule for duplicate readings.
    for n in nodes:
        names.setdefault(normalize(texts[n['id']]), n['id'])
    matched = {v: k for k, v in names.items() if k in reference['labels']}
    results = {}
    for method, paths in predictions.items():
        metrics = evaluate_labels(nodes, paths.keys(), texts, reference)
        edge = metrics['edge']
        edge.update(missed=edge['reference']-edge['hits'], extra=edge['predicted']-edge['hits'])
        records = []
        reversed_count = 0
        for (source, target), line in sorted(paths.items()):
            pair = matched.get(source), matched.get(target)
            correct = pair in gold
            if not correct and pair[::-1] in gold:
                reversed_count += 1
            records.append(dict(source=source, target=target, path=_compact(line), correct=correct))
        edge['reversed'] = reversed_count
        hits = set(map(tuple, metrics['correct_edges']))
        missing = [[original_labels[a], original_labels[b]] for a, b in sorted(gold - hits)]
        results[method] = dict(node=metrics['node'], edge=edge, routes=records, missing_pairs=missing)
    tracer_file = ROOT / 'notebooks' / 'color_connector_tracing.py'
    return dict(image=str(IMAGE.relative_to(ROOT)), image_sha256=sha256(IMAGE.read_bytes()).hexdigest(),
                tracer_sha256=sha256(tracer_file.read_bytes()).hexdigest(),
                reference_sha256=sha256(reference_file.read_bytes()).hexdigest(), nodes=nodes,
                ocr=dict(model=MODEL, revision=REVISION), methods=results)


def draw_arrow(draw, points, color):
    path = [tuple(p) for p in points]
    draw.line(path, fill=color, width=5, joint='curve')
    # Estimate the destination tangent over several pixels rather than the last stair step.
    x, y = path[-1]
    previous = next((p for p in reversed(path[:-1]) if math.dist(p, (x, y)) >= 10), path[0])
    length = math.dist(previous, (x, y))
    if length:
        dx, dy = (x-previous[0])/length, (y-previous[1])/length
        draw.polygon([(x, y), (x-13*dx-5*dy, y-13*dy+5*dx), (x-13*dx+5*dy, y-13*dy-5*dx)], fill=color)


def overlay(report):
    """Use native image coordinates and mark every directed path at its destination."""
    with Image.open(IMAGE) as original:
        source = Image.new('RGBA', original.size, 'white')
        source.alpha_composite(original.convert('RGBA'))
    backdrop = Image.blend(source.convert('RGB'), Image.new('RGB', source.size, 'white'), .27)
    margin, heading, footer = 18, 70, 45
    w, h = source.size
    drawing = Image.new('RGB', (3*w + 4*margin, h+heading+footer), 'white')
    pen = ImageDraw.Draw(drawing)
    title, text = ImageFont.load_default(size=25), ImageFont.load_default(size=17)
    inherited, added, wrong = '#1d5390', '#007568', '#b44529'
    baseline = {(r['source'], r['target']) for r in report['methods']['baseline']['routes']}
    for i, (method, name) in enumerate(TITLES.items()):
        x = margin + i*(w+margin)
        result = report['methods'][method]
        counts = result['edge']
        pen.text((x, 4), name, font=title, fill='#172935')
        pen.text((x, 40), f"{counts['hits']} of {counts['reference']} connections correct · {counts['extra']} extra",
                 font=text, fill='#405461')
        picture = backdrop.copy()
        ink = ImageDraw.Draw(picture)
        for route in result['routes']:
            existing = (route['source'], route['target']) in baseline
            color = (inherited if existing else added) if route['correct'] else wrong
            draw_arrow(ink, route['path'], color)
        drawing.paste(picture, (x, heading))
        pen.rectangle((x-1,heading-1,x+w,heading+h), outline='#b3bec6')
    x = margin
    for swatch, label in [(inherited, 'Existing correct route'), (added, 'Additional correct route'),
                          (wrong, 'Incorrect endpoint pair')]:
        pen.line((x, heading+h+22, x+36, heading+h+22), fill=swatch, width=5)
        pen.text((x+46, heading+h+10), label, font=text, fill='#172935')
        x += math.ceil(pen.textlength(label, font=text)) + 80
    return drawing


def read_nodes(saved, live):
    nodes = detect_fork_geometry(IMAGE)['nodes']
    if live or not saved.is_file():
        from live_recovery import read_node_crops
        texts = read_node_crops(IMAGE, nodes)
        return [dict(node, ocr_text=text, label=' '.join(text.split()))
                for node, text in zip(nodes, texts, strict=True)]
    previous = json.loads(saved.read_text(encoding='utf-8'))
    if previous['ocr'] != dict(model=MODEL, revision=REVISION):
        raise ValueError('Saved example uses a different OCR model or revision')
    if previous['image_sha256'] != sha256(IMAGE.read_bytes()).hexdigest():
        raise ValueError('Saved example labels belong to a different screenshot')
    if [(n['id'], n['box']) for n in nodes] != [(n['id'], n['box']) for n in previous['nodes']]:
        raise ValueError('Saved example labels belong to different node crops')
    return previous['nodes']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live-ocr', action='store_true', help='Reread fixed crops with the pinned local GLM.')
    args = parser.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    saved = DATA / 'example.json'
    report = evaluate(read_nodes(saved, args.live_ocr))
    publish(saved, report)
    overlay(report).save(DATA / 'example-routes.png')
    for name, result in report['methods'].items():
        print(f"{name}: {result['edge']['hits']}/{result['edge']['reference']} directed connections"
              f", {result['edge']['extra']} extra")


if __name__ == '__main__':
    main()
