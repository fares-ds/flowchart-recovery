"""Measure a routing change on FlowGen using notebook 06's saved automatic nodes and OCR."""
import argparse
from collections import defaultdict
import json
from statistics import fmean

import numpy as np

from arrow_detector.detect import publish, selected
from flowgen_study import ROOT, STUDY, read_triples
from screenshot_study import DATA, SPLITS, digest, file_hash, score, summarize


OUTPUT = ROOT / 'data' / 'generated-arrows' / 'results'


def paired_change(rows):
    """Bootstrap whole diagrams within renderer and difficulty, retaining paired predictions."""
    strata = defaultdict(list)
    for row in rows:
        difference = row['candidate']['f1'] - row['baseline']['f1']
        strata[row['renderer'], row['difficulty']].append(difference)
    rng = np.random.default_rng(2026)
    draws = np.zeros(10000)
    differences = []
    for key in sorted(strata):
        values = strata[key]
        draws += rng.choice(values, size=(len(draws), len(values))).sum(axis=1)
        differences.extend(values)
    # The pilot has one image per stratum and cannot estimate within-stratum uncertainty.
    interval = (np.quantile(draws / len(rows), [.025, .975]).tolist()
                if all(len(v) > 1 for v in strata.values()) else None)
    return dict(mean=fmean(differences), interval_95=interval,
                improved=sum(d > 0 for d in differences), declined=sum(d < 0 for d in differences),
                tied=sum(d == 0 for d in differences))


def transfer(split):
    from connector_tracing import trace_connectors

    rows = selected(split)
    cache = DATA / 'geometry' / f'{split}.json'
    saved = json.loads(cache.read_text())
    if (saved['method'] != 'geometry' or saved['split'] != split
            or digest(saved['settings']) != saved['settings_sha256']
            or saved['images'].keys() != {r['id'] for r in rows}):
        raise ValueError(f'Invalid notebook 06 cache for {split}')
    results, diagrams = [], []
    for sample in rows:
        key = sample['id']
        original = saved['images'][key]
        graph = original['graph']
        image = STUDY / 'cache' / sample['image']
        if not (file_hash(image) == sample['image_sha256'] == original['image_sha256'] == graph['image']['sha256']):
            raise ValueError(f'Screenshot or cached node checksum differs for {key}')
        boxes = [dict(id=n['id'], box=n['box']) for n in graph['nodes']]
        routes = trace_connectors(image, boxes)
        candidate = [dict(source=a, target=b) for a, b in sorted(routes)]

        labels = STUDY / 'cache' / sample['triples']
        if file_hash(labels) != sample['triples_sha256']:
            raise ValueError(f'Triples checksum differs for {key}')
        triples = read_triples(labels)
        info = dict(id=key, split=split, renderer=sample['renderer'], difficulty=sample['difficulty'])
        row = dict(info, candidate_edges=candidate)
        for name, edges in [('baseline', graph['edges']), ('candidate', candidate)]:
            metrics = score(dict(nodes=graph['nodes'], edges=edges), triples)
            results.append(dict(info, method=name, **metrics))
            row[name] = metrics['edge']
        diagrams.append(row)
    return dict(split=split, cache_sha256=file_hash(cache), settings_sha256=saved['settings_sha256'],
                code_sha256={p: file_hash(ROOT / 'notebooks' / p) for p in
                             ['arrow_tracing.py', 'head_tracing.py', 'connector_tracing.py', 'connector_transfer.py',
                              'screenshot_study.py', 'flowgen_study.py']},
                groups=summarize(results), paired=paired_change(diagrams), diagrams=diagrams)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=SPLITS, default='heldout')
    args = parser.parse_args()
    report = transfer(args.split)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    publish(OUTPUT / f'flowgen-{args.split}.json', report)
    for group in report['groups']:
        if group['renderer'] == 'all':
            edge = group['edge']
            print(f"{group['method']}, {group['diagrams']} diagrams: F1 {edge['f1']:.1%}, "
                  f"{edge['hits']} correct of {edge['predicted']} predicted and {edge['reference']} reference")
