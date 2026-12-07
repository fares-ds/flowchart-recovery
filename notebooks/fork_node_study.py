"""Compare two screenshot node detectors with notebook 07's connector tracer held fixed."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json

import numpy as np

from arrow_detector.detect import publish
from connector_tracing import trace_connectors
import generated_arrow_study as tracing
from screenshot_geometry import detect_geometry


DATA = tracing.ROOT / 'data' / 'fork-study'
RESULTS = DATA / 'results'
SPLITS = ('dev', 'regression', 'fresh')
METHODS = ('baseline', 'candidate')


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def settings():
    config = tracing._settings(tracing.METHODS)
    for name in ('fork_geometry.py', 'fork_node_study.py'):
        config['code'][name] = fingerprint(tracing.ROOT / 'notebooks' / name)
    historic = read(tracing.RESULTS / 'dev.json')['settings']['code']
    for name in ('connector_tracing.py', 'head_tracing.py', 'arrow_tracing.py', 'screenshot_geometry.py'):
        if config['code'][name] != historic[name]:
            raise ValueError(f'{name} differs from the frozen notebook 07 comparison.')
    return config


def group_rows(rows):
    summaries = tracing._group_summary(rows)
    for g in summaries:
        g.pop('boxes')
        node = g['node']
        node['false_positive'] = node['predicted'] - node['hits']
        node['false_negative'] = node['reference'] - node['hits']
        members = [r for r in rows if r['method'] == g['method']
                   and g['factor'] in ('all', r['factor']) and g['variant'] in ('all', r['variant'])]
        for name in ('blank', 'probe_nodes'):
            g[name] = {k: sum(r[name][k] for r in members) for k in ('hits', 'reference')}
    return summaries


def paired_intervals(strata):
    """Resample whole layouts within each feature, keeping both detectors and all variants together."""
    rng = np.random.default_rng(1701)
    draws = np.zeros((2000, 3))
    total = np.zeros(3)
    for members in strata:
        # Each layout stores the sum of its diagram F1 differences and the number of images.
        totals = np.array([[sum(r[0] for r in layout), sum(r[1] for r in layout), len(layout)]
                           for layout in members])
        total += totals.sum(axis=0)
        indices = rng.integers(len(members), size=(len(draws), len(members)))
        draws += totals[indices].sum(axis=1)
    report = dict(diagrams=int(total[2]), layouts=sum(len(s) for s in strata))
    for i, metric in enumerate(('node', 'edge')):
        report[metric] = dict(delta=float(total[i] / total[2]),
                              interval=np.quantile(draws[:, i] / draws[:, 2], [.025, .975]).tolist())
    return report


def differences(rows):
    by_diagram = defaultdict(dict)
    for row in rows:
        key = (row['factor'], row['pair_id'], row['id'])
        if row['method'] in by_diagram[key]:
            raise ValueError(f'Duplicate {row["method"]} result for {row["id"]}.')
        by_diagram[key][row['method']] = row
    layouts = defaultdict(lambda: defaultdict(list))
    for (factor, pair, diagram), methods in sorted(by_diagram.items()):
        if set(methods) != set(METHODS):
            raise ValueError(f'Incomplete detector comparison for {diagram}.')
        a, b = (methods[m] for m in METHODS)
        layouts[factor][pair].append([b[k]['f1'] - a[k]['f1'] for k in ('node', 'edge')])
    strata = {factor: list(pairs.values()) for factor, pairs in layouts.items()}
    return [dict(factor=f, **paired_intervals([layouts])) for f, layouts in strata.items()] + [
        dict(factor='all', **paired_intervals(strata.values()))]


def compare(sample, image):
    from fork_geometry import detect_fork_geometry

    rows = []
    for method, detector in zip(METHODS, (detect_geometry, detect_fork_geometry), strict=True):
        inputs = tracing._anonymous(detector(image)['nodes'])
        routes = trace_connectors(image, inputs) if inputs else {}
        # The manifest's geometry, graph and text enter only after inference.
        scores = tracing.score(routes, inputs, sample['nodes'], sample['edges'])
        matches = tracing.match_nodes(inputs, sample['nodes'])
        node = scores['node']
        node.update(false_positive=node['predicted'] - node['hits'], false_negative=node['reference'] - node['hits'])
        blank = {n['id'] for n in sample['nodes'] if not n['label'].strip()}
        for name, subset in [('blank', blank), ('probe_nodes', set(sample.get('probe_nodes', [])))]:
            scores[name] = dict(hits=len(subset.intersection(matches.values())), reference=len(subset))
        rows.append(dict(id=sample['id'], factor=sample['feature'], pair_id=sample['pair_id'],
                         variant=sample['variant'], method=method, boxes='automatic', matches=matches, **scores))
    return rows


def evaluate(split):
    config = settings()
    if split != 'dev':
        if not (RESULTS / 'dev.json').exists() or read(RESULTS / 'dev.json')['settings'] != config:
            raise ValueError('Run the same detector and tracer on development diagrams first.')
    if split == 'fresh':
        base = DATA
        manifest_split = 'fresh'
    else:
        base = tracing.DATA
        manifest_split = 'dev' if split == 'dev' else 'test'
    manifest = base / 'manifest.json'
    samples = [s for s in read(manifest)['cases'] if s['split'] == manifest_split]
    if not samples or len({s['id'] for s in samples}) != len(samples):
        raise ValueError(f'Empty or duplicate sample in {manifest_split}.')
    pairs = defaultdict(list)
    for s in samples:
        pairs[s['feature'], s['pair_id']].append(s['variant'])
    if any(sorted(variants) != ['control', 'treatment'] for variants in pairs.values()):
        raise ValueError(f'Incomplete or repeated layout pair in {manifest_split}.')

    historic = {}
    if split != 'fresh':
        historic = {r['id']: r for r in read(tracing.RESULTS / f'{manifest_split}.json')['rows']
                    if r['boxes'] == 'automatic' and r['method'] == 'candidate'}
        if historic.keys() != {s['id'] for s in samples}:
            raise ValueError('The comparison no longer has the same diagrams as notebook 07.')
    rows = []
    for sample in samples:
        image = base / sample['image']
        if fingerprint(image) != sample['image_sha256']:
            raise ValueError(f'Screenshot checksum differs for {sample["id"]}.')
        baseline, candidate = compare(sample, image)
        if historic:
            old = historic[sample['id']]
            if any(old[k] != baseline[k] for k in ('edge', 'focal', 'inputs', 'routes')):
                raise ValueError(f'The original detector and frozen tracer differ from notebook 07 on {sample["id"]}.')
        rows.extend((baseline, candidate))
    return dict(split=split, manifest_sha256=fingerprint(manifest), settings=config,
                groups=group_rows(rows), differences=differences(rows), rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=SPLITS, required=True)
    split = parser.parse_args().split
    result = evaluate(split)
    RESULTS.mkdir(exist_ok=True, parents=True)
    publish(RESULTS / f'{split}.json', result)
    for g in result['groups']:
        if g['variant'] == 'all' and g['factor'] == 'all':
            print(f"{split} {g['method']} ({g['diagrams']} PNGs): node F1 {g['node']['f1']:.1%}, "
                  f"extra boxes {g['node']['false_positive']}, missing nodes {g['node']['false_negative']}, "
                  f"directed-edge F1 {g['edge']['f1']:.1%}.")


if __name__ == '__main__':
    main()
