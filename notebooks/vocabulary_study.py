"""Trace and score open-vocabulary detections on notebook 04's twelve pilot diagrams."""
import argparse
from collections import defaultdict
import json
import math
from statistics import fmean

import arrow_experiment as baseline
from arrow_metrics import head_scores
from arrow_pilot import edge_score
from arrow_review import pilot_nodes, verified_image
from flowgen_study import ROOT, STUDY, graph_reference
from head_tracing import trace_from_heads


DATA = ROOT / 'data' / 'arrow-vocabulary'
PRIMARY = {'dino-text': 0.25, 'owl-text': 0.10, 'owl-example': 0.10}
THRESHOLDS = (0.05, 0.10, 0.25)
MODELS = {
    'dino': ('IDEA-Research/grounding-dino-tiny', 'a2bb814dd30d776dcf7e30523b00659f4f141c71'),
    'owl': ('google/owlv2-base-patch16-ensemble', 'cfd3195ba4ea9592eec887ded089f4c08eff231d'),
}
EXAMPLE = {'image': 'data/flowgen-dev/graphviz_121.png',
           'image_sha256': 'a76950d5dc446c96bfe8f94b5da17ea4c99a5e19bafb76b17a92b5b74c80e3af',
           'crop': [265, 703, 284, 724], 'canvas': [27, 27]}


def _load_detections(method, selected, references):
    export = json.loads((DATA / f'{method}.json').read_text())
    images = export['images']
    geometry = {'tile': 960, 'max_stride': 800, 'min_score': THRESHOLDS[0], 'merge_iou': 0.45}
    metadata = export.get('metadata', {})
    model, query = method.split('-')
    if ((metadata.get('model'), metadata.get('revision')) != MODELS[model]
            or metadata.get('prompt') != ('arrowhead.' if query == 'text' else None)
            or metadata.get('exemplar') != (EXAMPLE if query == 'example' else None)):
        raise ValueError(f'Unexpected model revision or query for {method}.')
    if any(metadata.get(k) != v for k, v in geometry.items()):
        raise ValueError(f'Incompatible tiling, score floor or suppression for {method}.')
    if export['run'] != method or images.keys() != {s['id'] for s in selected}:
        raise ValueError(f'{method} detections must cover the twelve pilot images.')
    for sample in selected:
        key = sample['id']
        row = images[key]
        width, height = references[key]['width'], references[key]['height']
        if row['image_sha256'] != sample['image_sha256'] or row['size'] != [width, height]:
            raise ValueError(f'Detection provenance or dimensions differ for {key}.')
        for item in row['detections']:
            x0, y0, x1, y1 = item['box']
            if not (all(type(v) is int for v in item['box'])
                    and 0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height
                    and THRESHOLDS[0] <= item['score'] <= 1):
                raise ValueError(f'Invalid native detection in {key}.')
        if row['tiles'] < 1 or not math.isfinite(row['seconds']) or row['seconds'] < 0:
            raise ValueError(f'Invalid inference timing or tile count for {key}.')
    return images


def _references(selected):
    ids = {s['id'] for s in selected}
    path = STUDY / 'references.jsonl'
    records = {}
    with path.open(encoding='utf-8') as file:
        for line in file:
            row = json.loads(line)
            if row['id'] in ids:
                records[row['id']] = row
    if records.keys() != ids:
        raise ValueError('Missing pilot graph reference.')
    return records


def _expected(reference, nodes):
    labels, edges, _ = graph_reference(reference['triples'])
    ids = {node['label']: node['id'] for node in nodes}
    if labels != ids.keys():
        raise ValueError(f"Reviewed nodes disagree with the reference in {reference['id']}.")
    return {(ids[source], ids[target]) for source, _, target in edges}


def _threshold_boxes(detections, threshold):
    # Suppression was done by descending score on the native image at the 0.05 floor.
    # Use the same canonical box order as the YOLO worker for the shared tracer.
    return sorted(item['box'] for item in detections if item['score'] >= threshold)


def _trace_key(sample, nodes, detections, tracer_hashes):
    return baseline._digest([sample['image_sha256'], nodes, detections, THRESHOLDS, tracer_hashes])


def _tracer_hashes():
    return [baseline._file_hash(ROOT / 'notebooks' / name) for name in ('head_tracing.py', 'arrow_tracing.py')]


def trace(method):
    selected = baseline.samples('pilot')
    images = _load_detections(method, selected, _references(selected))
    tracer_hashes = _tracer_hashes()
    path = DATA / f'{method}-routes.json'
    saved = json.loads(path.read_text()) if path.exists() else {}
    if not saved.keys() <= images.keys():
        saved = {}  # A route export from a different pilot cannot be resumed.
    for sample in selected:
        key = sample['id']
        nodes, _ = baseline._inputs(sample, None, None)
        detections = images[key]['detections']
        fingerprint = _trace_key(sample, nodes, detections, tracer_hashes)
        cached = saved.get(key, {})
        if (cached.get('inputs') == fingerprint
                and cached.get('routes', {}).keys() == {str(t) for t in THRESHOLDS}):
            continue
        image = verified_image(sample)
        by_threshold = {}
        for threshold in THRESHOLDS:
            boxes = _threshold_boxes(detections, threshold)
            routes = trace_from_heads(image, nodes, boxes)
            by_threshold[str(threshold)] = [dict(source=r['source'], target=r['target'],
                                                path=baseline._compact(r['path'])) for r in routes]
        saved[key] = dict(inputs=fingerprint, routes=by_threshold)
        baseline._save(path, saved)
        print(f'{method} {key} traced at all three thresholds', flush=True)


def _metric_row(method, threshold, renderer, diagrams):
    scores = [d['graph'] for d in diagrams]
    return dict(method=method, threshold=threshold, renderer=renderer, diagrams=len(diagrams),
                boxes=None if method == 'A' else sum(len(d['boxes']) for d in diagrams),
                **{k: sum(s[k] for s in scores) for k in ('hits', 'predicted', 'actual')},
                **{k: fmean(s[k] for s in scores) for k in ('precision', 'recall', 'f1')})


def _summaries(method, threshold, by_renderer):
    all_pages = [r for rows in by_renderer.values() for r in rows]
    yield _metric_row(method, threshold, 'all', all_pages)
    for renderer, rows in sorted(by_renderer.items()):
        yield _metric_row(method, threshold, renderer, rows)


def _score(routes, boxes, expected):
    pairs = [(r['source'], r['target']) for r in routes]
    return dict(graph=edge_score(expected, pairs), routes=routes, boxes=boxes)


def report():
    """Rescore saved routes without model inference; read signed pilot reviews if available."""
    selected = baseline.samples('pilot')
    references = _references(selected)
    expected = {s['id']: _expected(references[s['id']], pilot_nodes(s)) for s in selected}
    detail = {s['id']: {} for s in selected}
    yolo = baseline._boxes('pilot')
    settings = baseline._settings()
    primary, sensitivity, timings = [], [], []
    reviews, signed_heads = [], {}
    baseline_rows = defaultdict(lambda: defaultdict(list))
    for s in selected:
        key = s['id']
        review = baseline._review(s)
        if review:
            pairs = {(r['source'], r['target']) for r in review['routes']}
            reviews.append(dict(id=key, heads=len(review['heads']), routes=len(review['routes']),
                                marked_pairs=len(pairs), logical_pairs=len(expected[key]),
                                matching_pairs=len(pairs & expected[key])))
            signed_heads[key] = review['heads']
        nodes, marks = baseline._inputs(s, None, yolo[key])
        saved = json.loads(baseline._record_path(s).read_text())['methods']
        for method in ('A', 'C'):
            if saved[method]['inputs'] != baseline._method_key(method, s, nodes, marks[method], settings):
                raise ValueError(f'Stale notebook 04 {method} inputs on {key}.')
            row = _score(saved[method]['routes'], marks[method] or [], expected[key])
            detail[key][method] = row
            baseline_rows[method][s['renderer']].append(row)
    primary.extend(_summaries('A', None, baseline_rows['A']))
    primary.extend(_summaries('C', 0.25, baseline_rows['C']))

    tracer_hashes = _tracer_hashes()
    for method, cutoff in PRIMARY.items():
        images = _load_detections(method, selected, references)
        saved = json.loads((DATA / f'{method}-routes.json').read_text())
        if saved.keys() != detail.keys():
            raise ValueError(f'Incomplete {method} routes. Run the trace command.')
        grouped = defaultdict(lambda: defaultdict(list))
        for s in selected:
            key = s['id']
            nodes, _ = baseline._inputs(s, None, None)
            detections = images[key]['detections']
            record = saved[key]
            if (record.get('inputs') != _trace_key(s, nodes, detections, tracer_hashes)
                    or record.get('routes', {}).keys() != {str(t) for t in THRESHOLDS}):
                raise ValueError(f'{method} routes are stale or incomplete on {key}. Run the trace command.')
            for t in THRESHOLDS:
                values = _score(record['routes'][str(t)], _threshold_boxes(detections, t), expected[key])
                grouped[t][s['renderer']].append(values)
                if t == cutoff:
                    detail[key][method] = values
        for t, renderers in grouped.items():
            rows = list(_summaries(method, t, renderers))
            sensitivity.extend(rows)
            if t == cutoff:
                primary.extend(rows)
        timings.append(dict(method=method, diagrams=len(images), tiles=sum(i['tiles'] for i in images.values()),
                            seconds=sum(i['seconds'] for i in images.values())))

    heads = []
    if signed_heads:
        for method in ('C', *PRIMARY):
            matches = [head_scores(detail[key][method]['boxes'], marks) for key, marks in signed_heads.items()]
            hits, predicted, reference = (sum(m[k] for m in matches) for k in ('hits', 'predicted', 'reference'))
            heads.append(dict(method=method, diagrams=len(matches), hits=hits, predicted=predicted,
                              reference=reference, precision=hits/predicted if predicted else None,
                              recall=hits/reference if reference else None))
    return dict(primary=primary, sensitivity=sensitivity, head_diagnostics=heads, reviews=reviews,
                timings=timings, detail=detail, expected=expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('trace', 'report'))
    parser.add_argument('--method', choices=PRIMARY, help='trace just one detector run')
    args = parser.parse_args()
    if args.action == 'trace':
        for name in ([args.method] if args.method else PRIMARY):
            trace(name)
    else:
        result = report()
        for row in result['primary']:
            if row['renderer'] == 'all':
                print(f"{row['method']:12} {row['hits']:3}/{row['actual']} directed pairs, "
                      f"mean precision {row['precision']:.1%}, recall {row['recall']:.1%}, F1 {row['f1']:.1%}")


if __name__ == '__main__':
    main()
