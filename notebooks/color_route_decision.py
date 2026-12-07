"""Apply the notebook 10 promotion criteria and illustrate a held-out error."""
from collections import defaultdict
import numpy as np
from PIL import Image

from arrow_overlays import overview
from color_connector_study import (DATA, case_path, file_hash, matched_labels, publish, read,
                                   read_triples, reference_graph)


def promotion_criteria(scores, paths, example):
    baseline, strict = scores['baseline'], scores['strict']
    return {
        'more_correct': strict['hits'] > baseline['hits'],
        'precision_maintained': strict['precision'] >= baseline['precision'],
        'mean_f1_improved': strict['mean_f1'] > baseline['mean_f1'],
        'generated_path_maintained': paths['strict'] >= paths['baseline'],
        'example_complete': example['hits'] == example['predicted'] == example['reference'] == 9,
    }


def paired_interval(rows):
    """Paired diagram bootstrap within each of the twelve sampling strata."""
    rng = np.random.default_rng(2026)
    groups = defaultdict(list)
    for row in rows:
        groups[row['renderer'], row['difficulty']].append(row['strict']['f1'] - row['baseline']['f1'])
    draws = np.zeros(10_000)
    for deltas in groups.values():
        draws += rng.choice(deltas, size=(len(draws), len(deltas))).sum(axis=1)
    return np.quantile(draws / len(rows), [.025, .975]).tolist()


def select_error(samples, inputs, readings, paths):
    """Prefer an added wrong pair with both labels matched, then an unmapped endpoint."""
    cases = []
    for s in samples:
        key = s['id']
        reference = reference_graph(read_triples(case_path(s, 'triples')))
        expected = set(map(tuple, reference['edges']))
        nodes = inputs[key]
        mapping = matched_labels(nodes, readings[key], reference)
        for method in ('strict', 'color'):
            for e in paths[key][method]:
                a, b = e['source'], e['target']
                labels = mapping.get(a), mapping.get(b)
                if labels in expected:
                    continue
                reason = ('unmatched endpoint label' if None in labels else
                          'reversed' if labels[::-1] in expected else 'incorrect connection')
                priority = (method != 'strict', None in labels, reason != 'reversed', len(nodes), key, a, b)
                details = dict(id=key, method=method, source=a, target=b, source_text=readings[key][a],
                               target_text=readings[key][b], reason=reason)
                cases.append((priority, s, e, details))
    if not cases:
        return None
    _, sample, edge, case = min(cases, key=lambda item: item[0])
    path = case_path(sample, 'image')
    ends = [n for n in inputs[case['id']] if n['id'] in (case['source'], case['target'])]
    points = edge['path'] + [point for n in ends for point in (n['box'][:2], n['box'][2:])]
    xs, ys = zip(*points)
    with Image.open(path) as image:
        region = (max(0, min(xs)-36), max(0, min(ys)-36), min(image.width, max(xs)+36), min(image.height, max(ys)+36))
    overlay = overview(path, ends, region=region, limit=(1100, 700),
                       paths={(edge['source'], edge['target']): edge['path']}, expected=set())
    overlay.save(DATA / 'failure-routes.png')
    return case


def main():
    flow = read(DATA / 'flowgen-report.json')
    samples = read(DATA / 'samples.json')['samples']
    artifacts = {}
    for category in ('boxes', 'labels', 'routes'):
        path = DATA / (category + '.json')
        if file_hash(path) != flow['hashes'][category]:
            raise ValueError(f'{path} changed after scoring.')
        artifacts[category] = read(path)['diagrams']
    generated = read(DATA / 'generated-report.json')
    paths = {r['method']: r['path']['f1_2x'] for r in generated['groups']
             if r['corpus'] == r['factor'] == 'all'}
    example_report = read(DATA / 'example.json')
    source_hash = read(DATA / 'routes.json')['settings']['source']['color_connector_tracing.py']
    if (generated['settings']['code']['color_connector_tracing.py'] != source_hash
            or example_report['tracer_sha256'] != source_hash):
        raise ValueError('The screenshot, generated set and fresh panel must share the frozen tracer.')
    example = example_report['methods']['strict']['edge']
    scores = flow['groups']['all']
    criteria = promotion_criteria(scores, paths, example)
    report = dict(promote=all(criteria.values()), criteria=criteria, results=scores, example=example,
                  generated_path_f1_2x=paths, paired_mean_f1_delta_95=paired_interval(flow['diagrams']),
                  failure=select_error(samples, artifacts['boxes'], artifacts['labels'], artifacts['routes']),
                  sha256={f: file_hash(DATA / f) for f in ('example.json','flowgen-report.json','generated-report.json')})
    publish(DATA / 'decision.json', report)
    print('Promote:', report['promote'], criteria)
    print('Selected error:', report['failure'])


if __name__ == '__main__':
    main()
