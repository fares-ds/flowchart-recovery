"""Score notebook 10's three tracers against known, renderer-derived arrow geometry."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean

from arrow_detector.detect import publish
import generated_arrow_study as generated


ROOT = generated.ROOT
DATA = ROOT / 'data'
METHODS = ('baseline', 'color', 'strict')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def summarize(rows):
    """Pool directed endpoints across diagrams; average each diagram's path F1."""
    edge = {k: sum(r['edge'][k] for r in rows)
            for k in ('hits', 'predicted', 'reference', 'missed', 'reversed', 'unmapped')}
    edge.update(generated._metrics(edge['hits'], edge['predicted'], edge['reference']))
    edge['extra'] = edge['predicted'] - edge['hits']
    for metric in ('precision', 'recall', 'f1'):
        edge['mean_' + metric] = fmean(r['edge'][metric] for r in rows)
    path = {k: fmean(r['path'][k] for r in rows) for k in ('f1_1x', 'f1_2x')}
    focal = {k: sum(r['focal'][k] for r in rows) for k in ('hits', 'reference')}
    return dict(diagrams=len(rows), edge=edge, path=path, focal=focal)


def evaluate():
    from color_connector_tracing import compare_tracers

    rows = []
    inputs = {}
    # Notebook 08 already froze the fork-aware, screenshot-only detections.
    for corpus, folder, split, previous in [('generated', 'generated-arrows', 'test', 'regression'),
                                            ('fork', 'fork-study', 'fresh', 'fresh')]:
        manifest = DATA / folder / 'manifest.json'
        frozen = DATA / 'fork-study' / 'results' / f'{previous}.json'
        prior = read(frozen)
        if digest(manifest) != prior['manifest_sha256']:
            raise ValueError(f'{manifest} differs from the manifest used to freeze the boxes')
        snapshots = {r['id']: r for r in prior['rows'] if r['method'] == 'candidate'}
        samples = [s for s in read(manifest)['cases'] if s['split'] == split]
        if snapshots.keys() != {s['id'] for s in samples} or len(snapshots) != len(samples):
            raise ValueError(f'Frozen detections and {split} images must agree one to one')
        inputs[corpus] = dict(split=split, diagrams=len(samples), manifest_sha256=digest(manifest),
                              frozen_boxes_sha256=digest(frozen))
        for s in samples:
            image = manifest.parent / s['image']
            if digest(image) != s['image_sha256']:
                raise ValueError(f'Image checksum mismatch for {s["id"]}')
            historical = snapshots[s['id']]
            boxes = historical['inputs']
            outputs = compare_tracers(image, boxes)
            if set(outputs) != set(METHODS):
                raise ValueError(f'Incomplete method comparison for {s["id"]}')
            for method in METHODS:
                scored = generated.score(outputs[method], boxes, s['nodes'], s['edges'])
                if method == 'baseline' and scored['routes'] != historical['routes']:
                    raise ValueError(f'Baseline paths changed on {s["id"]}')
                path = {f'f1_{k}x': scored['path']['tolerance'][k]['f1'] for k in (1, 2)}
                rows.append(dict(id=s['id'], corpus=corpus, factor=s['feature'], variant=s['variant'],
                                 method=method, edge=scored['edge'], path=path, focal=scored['focal']))

    groups = defaultdict(list)
    for row in rows:
        for corpus, factor in [('all', 'all'), (row['corpus'], 'all'), (row['corpus'], row['factor'])]:
            groups[corpus, factor, row['method']].append(row)
    summary = [dict(corpus=c, factor=f, method=m, **summarize(members))
               for (c, f, m), members in sorted(groups.items())]
    settings = generated._settings(generated.METHODS)
    settings['methods'] = list(METHODS)
    for name in ('color_connector_tracing.py', 'color_route_evaluation.py'):
        settings['code'][name] = digest(ROOT / 'notebooks' / name)
    return dict(inputs=inputs, settings=settings, groups=summary, diagrams=rows)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DATA / 'connector-study' / 'generated-report.json')
    args = parser.parse_args()
    report = evaluate()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    publish(args.output, report)
    for group in report['groups']:
        if group['factor'] == 'all' and group['corpus'] == 'all':
            edge = group['edge']
            print(f"{group['method']}: {edge['hits']}/{edge['reference']} directed connections, "
                  f"{edge['extra']} extra, mean 2x-width path F1 {group['path']['f1_2x']:.2%}")


if __name__ == '__main__':
    main()
