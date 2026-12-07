"""Compare pixel tracers on paired, rendered diagrams with automatically known geometry."""
import argparse
from collections import defaultdict
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from statistics import fmean

import cv2
import numpy as np

from arrow_detector.detect import publish
from arrow_experiment import _compact
from arrow_metrics import _assignment, route_scores
from arrow_tracing import trace_arrows
from screenshot_geometry import detect_geometry


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'generated-arrows'
RESULTS = DATA / 'results'
METHODS = ('baseline', 'candidate')
BOXES = ('automatic', 'renderer')


def _iou(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    overlap = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap
    return overlap / union if union else 0.


def match_nodes(predicted, reference):
    """At IoU >= 0.5 maximize match count first, then total IoU. No edge information."""
    weights = {}
    for i, pred in enumerate(predicted):
        for j, gold in enumerate(reference):
            iou = _iou(pred['box'], gold['box'])
            if iou >= .5:
                weights[i, j] = iou
    return {predicted[i]['id']: reference[j]['id'] for i, j in _assignment(weights, max_count=True)}


def _metrics(hits, predicted, reference):
    return dict(hits=hits, predicted=predicted, reference=reference,
                precision=hits/predicted if predicted else 0., recall=hits/reference if reference else 0.,
                f1=2*hits/(predicted+reference) if predicted+reference else 0.)


def score(predicted, inputs, reference_nodes, reference_edges):
    assignment = match_nodes(inputs, reference_nodes)
    expected = {(edge['source'], edge['target']) for edge in reference_edges}
    if len(expected) != len(reference_edges):
        raise ValueError('This generated graph has parallel directed pairs; score physical instances separately.')
    records = []
    mapped = set()
    unassigned = 0
    for (a, b), line in sorted(predicted.items()):
        if a not in assignment or b not in assignment:
            unassigned += 1
        else:
            mapped.add((assignment[a], assignment[b]))
        records.append(dict(source=a, target=b, mapped_source=assignment.get(a), mapped_target=assignment.get(b),
                            path=_compact(line)))
    directed = _metrics(len(mapped & expected), len(predicted), len(expected))
    focal = {(e['source'], e['target']) for e in reference_edges if e.get('changed')}
    wrong = mapped - expected
    directed.update(reversed=sum((b, a) in expected for a, b in wrong),
                    unmapped=unassigned, missed=len(expected-mapped))
    geometry = route_scores(records, reference_edges)
    path = {k: geometry[k] for k in ('matched', 'extra', 'missed', 'tolerance')}
    return dict(node=_metrics(len(assignment), len(inputs), len(reference_nodes)),
                focal=dict(hits=len(mapped & focal), reference=len(focal)),
                edge=directed, path=path, inputs=inputs, routes=records)


def _group_summary(rows):
    """Pool edge counts but average precision, recall and F1 per diagram, including empty predictions."""
    groups = defaultdict(list)
    for row in rows:
        for factor, variant in [('all', 'all'), (row['factor'], 'all'), (row['factor'], row['variant'])]:
            groups[row['method'], row['boxes'], factor, variant].append(row)
    result = []
    for (method, boxes, factor, variant), members in sorted(groups.items()):
        group = dict(method=method, boxes=boxes, factor=factor, variant=variant, diagrams=len(members))
        for family in ('node', 'edge'):
            metrics = [r[family] for r in members]
            group[family] = {k: sum(v[k] for v in metrics) for k in metrics[0] if k not in ('precision', 'recall', 'f1')}
            group[family].update({k: fmean(v[k] for v in metrics) for k in ('precision', 'recall', 'f1')})
        for tolerance in (1, 2):
            group[f'path_f1_{tolerance}x'] = fmean(r['path']['tolerance'][tolerance]['f1'] for r in members)
        group['focal'] = {k: sum(r['focal'][k] for r in members) for k in ('hits', 'reference')}
        result.append(group)
    return result


def _paired(rows):
    pairs = defaultdict(dict)
    for row in rows:
        key = (row['method'], row['boxes'], row['factor'], row['pair_id'])
        if row['variant'] in pairs[key]:
            raise ValueError(f'Duplicate variant for {key}.')
        pairs[key][row['variant']] = row['edge']['f1']
    groups = defaultdict(list)
    for (method, boxes, factor, pair_id), scores in pairs.items():
        if set(scores) != {'control', 'treatment'}:
            raise ValueError(f'Incomplete pair {pair_id}.')
        groups[method, boxes, factor].append(scores['treatment'] - scores['control'])
    return [dict(method=m, boxes=b, factor=f, pairs=len(ds), treatment_minus_control=fmean(ds),
                 interval=_interval([ds]), improved=sum(d > 0. for d in ds),
                 tied=sum(d == 0. for d in ds), worse=sum(d < 0. for d in ds))
            for (m, b, f), ds in sorted(groups.items())]


def _interval(strata):
    """Percentile interval for a mean, resampling whole matched pairs within each feature."""
    rng = np.random.default_rng(1701)
    means = np.zeros(2000)
    for values in strata:
        draws = rng.choice(values, size=(len(means), len(values)), replace=True)
        means += draws.sum(axis=1)
    means /= sum(map(len, strata))
    return np.quantile(means, [.025, .975]).tolist()


def _method_deltas(rows):
    """Average the two paired tracer differences within each layout before bootstrapping."""
    groups = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        groups[r['boxes'], r['factor']][r['pair_id'], r['variant']][r['method']] = r['edge']['f1']
    comparisons = []
    all_gaps = defaultdict(list)
    for (boxes, factor), diagrams in sorted(groups.items()):
        pair_gaps = defaultdict(list)
        for (pair_id, _), scores in diagrams.items():
            if set(scores) != set(METHODS):
                raise ValueError(f'Missing method for {pair_id}')
            pair_gaps[pair_id].append(scores['candidate'] - scores['baseline'])
        gaps = [fmean(gaps) for gaps in pair_gaps.values()]
        all_gaps[boxes].append(gaps)
        comparisons.append(dict(boxes=boxes, factor=factor, pairs=len(gaps), diagrams=len(diagrams),
                                candidate_minus_baseline=fmean(gaps), interval=_interval([gaps])))
    for boxes, strata in all_gaps.items():
        values = [v for gaps in strata for v in gaps]
        comparisons.append(dict(boxes=boxes, factor='all', pairs=len(values), diagrams=2*len(values),
                                candidate_minus_baseline=fmean(values), interval=_interval(strata)))
    return comparisons


def _settings(methods):
    names = ['generated_arrow_study.py', 'arrow_tracing.py', 'screenshot_geometry.py',
             'arrow_metrics.py', 'arrow_experiment.py']
    if 'candidate' in methods:
        names.extend(('connector_tracing.py', 'head_tracing.py'))
    return dict(opencv=cv2.__version__, numpy=np.__version__, pillow=version('pillow'),
                networkx=version('networkx'), methods=list(methods),
                code={name: sha256((ROOT/'notebooks'/name).read_bytes()).hexdigest() for name in names})


def _anonymous(nodes):
    # Spatial order avoids leaking DOT IDs, source traversal order or labels to either tracer.
    boxes = sorted((list(map(int, n['box'])) for n in nodes), key=lambda b: (b[1], b[0], b[3], b[2]))
    return [dict(id=f'n{i}', box=box) for i, box in enumerate(boxes, 1)]


def evaluate(split, methods=METHODS):
    """Use renderer geometry for scoring and the diagnostic box condition. Tracers receive image and boxes only."""
    tracers = {'baseline': trace_arrows}
    if 'candidate' in methods:
        from connector_tracing import trace_connectors
        tracers['candidate'] = trace_connectors
    config = _settings(methods)
    if split == 'test':
        dev = RESULTS/'dev.json'
        if not dev.exists() or json.loads(dev.read_text())['settings'] != config:
            raise ValueError('Run the same tracer settings on the development split first.')
    rows = []
    manifest = json.loads((DATA/'manifest.json').read_text())
    samples = [s for s in manifest['cases'] if s['split'] == split]
    if not samples:
        raise ValueError(f'No generated examples for {split}.')
    for sample in samples:
        image = DATA/sample['image']
        if sha256(image.read_bytes()).hexdigest() != sample['image_sha256']:
            raise ValueError(f"PNG checksum mismatch for {sample['id']}")
        inputs = {'automatic': _anonymous(detect_geometry(image)['nodes']), 'renderer': _anonymous(sample['nodes'])}
        for boxes in BOXES:
            nodes = inputs[boxes]
            for method in methods:
                prediction = tracers[method](image, nodes) if nodes else {}
                scores = score(prediction, nodes, sample['nodes'], sample['edges'])
                rows.append(dict(id=sample['id'], pair_id=sample['pair_id'], factor=sample['feature'],
                                 variant=sample['variant'], method=method, boxes=boxes, **scores))
    sample_digest = sha256(json.dumps(samples, sort_keys=True).encode()).hexdigest()
    return dict(split=split, settings=config, samples_sha256=sample_digest, rows=rows,
                groups=_group_summary(rows), paired=_paired(rows),
                method_deltas=_method_deltas(rows) if len(methods) == 2 else [])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', required=True, choices=('dev', 'test'))
    parser.add_argument('--method', choices=METHODS, help='Run a single tracer during development.')
    args = parser.parse_args()
    if args.split == 'test' and args.method:
        parser.error('Use both frozen methods on the fresh test split.')
    result = evaluate(args.split, (args.method,) if args.method else METHODS)
    RESULTS.mkdir(parents=True, exist_ok=True)
    name = args.split + (f'-{args.method}' if args.method else '') + '.json'
    publish(RESULTS/name, result)
    for r in result['groups']:
        if r['variant'] == 'all':
            print(f"{r['boxes']:9} {r['method']:9} {r['factor']:10} n={r['diagrams']} "
                  f"edge P={r['edge']['precision']:.1%} R={r['edge']['recall']:.1%} F1={r['edge']['f1']:.1%}")


if __name__ == '__main__':
    main()
