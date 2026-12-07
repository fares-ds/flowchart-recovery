"""Freeze local OCR inputs, trace PNGs, and score the notebook 10 FlowGen comparison."""
import argparse
from collections import Counter
from statistics import fmean

import cv2
import numpy as np

from arrow_detector.detect import publish
from crop_ocr_study import evaluate_labels, read, reference_graph
from flowgen_study import ROOT, STUDY, normalize, read_triples
from fork_geometry import detect_fork_geometry
from live_ocr import MODEL, REVISION
from live_recovery import read_node_crops
from screenshot_study import file_hash

DATA = ROOT / 'data' / 'connector-study'
CACHE = STUDY / 'cache'
METHODS = ('baseline', 'color', 'strict')
GEOMETRY_CODE = ('fork_geometry.py', 'screenshot_geometry.py')
TRACE_CODE = ('color_connector_tracing.py', 'connector_tracing.py', 'head_tracing.py', 'arrow_tracing.py')


def code_hashes(files):
    return {name: file_hash(ROOT / 'notebooks' / name) for name in files}


def case_path(sample, field):
    path = CACHE / sample[field]
    if file_hash(path) != sample[field + '_sha256']:
        raise ValueError(f"Checksum mismatch for {path}")
    return path


def study_inputs(action):
    manifest = DATA / 'samples.json'
    samples = read(manifest)['samples']
    keys = [s['id'] for s in samples]
    strata = Counter((s['renderer'], s['difficulty']) for s in samples)
    if len(set(keys)) != 60 or len(strata) != 12 or set(strata.values()) != {5}:
        raise ValueError('Expected five unique samples per renderer and difficulty.')
    settings = dict(samples_sha256=file_hash(manifest), detector=code_hashes(GEOMETRY_CODE))
    boxes = None
    if action != 'boxes':
        boxes_file = DATA / 'boxes.json'
        saved = read(boxes_file)
        if saved['settings'] != settings or set(saved['diagrams']) != set(keys):
            raise ValueError('Rebuild boxes for this manifest and detector.')
        boxes = saved['diagrams']
        settings['boxes_sha256'] = file_hash(boxes_file)
    if action == 'labels':
        settings.update(model=MODEL, revision=REVISION, prompt='Text Recognition:', max_new_tokens=64,
                        source=code_hashes(('live_ocr.py', 'screenshot_recovery.py',
                                            'ocr_engines/crop_worker.py', 'ocr_engines/glm_worker.py')))
    elif action == 'routes':
        settings['source'] = code_hashes(TRACE_CODE)
    return samples, boxes, settings


def pack_paths(routes):
    # Store native coordinates. Within a panel we share the retained baseline
    # routes across methods; additional routes carry their own polylines.
    packed = []
    for (source, target), path in sorted(routes.items()):
        line = cv2.approxPolyDP(np.array(path, dtype=np.float32), .5, False).reshape(-1, 2)
        packed.append(dict(source=source, target=target, path=np.rint(line).astype(int).tolist()))
    return packed


def compare_image(path, nodes):
    from color_connector_tracing import compare_tracers
    methods = compare_tracers(path, [dict(id=n['id'], box=n['box']) for n in nodes])
    baseline = methods['baseline']
    result = {'baseline': pack_paths(baseline)}
    for method in ('color', 'strict'):
        if not baseline.keys() <= methods[method].keys():
            raise ValueError('A fallback removed baseline connections.')
        additions = {pair: line for pair, line in methods[method].items() if pair not in baseline}
        result[method] = pack_paths(additions)
    return result


def build(action):
    samples, boxes, settings = study_inputs(action)
    working = CACHE / '.connector-study-v1' / action
    working.mkdir(parents=True, exist_ok=True)
    diagrams = {}
    for i, sample in enumerate(samples, 1):
        key = sample['id']
        record_file = working / (sample['image_sha256'] + '.json')
        row = read(record_file) if record_file.exists() else {}
        if row.get('settings') != settings:
            path = case_path(sample, 'image')
            if action == 'boxes':
                result = detect_fork_geometry(path)['nodes']
            elif action == 'labels':
                texts = read_node_crops(path, boxes[key])
                result = {node['id']: text for node, text in zip(boxes[key], texts, strict=True)}
            else:
                result = compare_image(path, boxes[key])
            row = dict(settings=settings, result=result)
            publish(record_file, row)
        diagrams[key] = row['result']
        print(f'{action} {i}/{len(samples)}  {key}', flush=True)
    publish(DATA / f'{action}.json', dict(settings=settings, diagrams=diagrams))


def all_routes(record, method):
    return record['baseline'] if method == 'baseline' else record['baseline'] + record[method]


def matched_labels(nodes, texts, reference):
    # Match one prediction per reference label in the same order as notebook 09.
    known = set(reference['labels'])
    mapping = {}
    for node in nodes:
        label = normalize(texts[node['id']])
        if label in known:
            mapping[node['id']] = label
            known.remove(label)
    return mapping


def edge_counts(nodes, edges, texts, reference):
    pairs = [(e['source'], e['target']) for e in edges]
    metrics = evaluate_labels(nodes, pairs, texts, reference)['edge']
    expected = set(map(tuple, reference['edges']))
    mapping = matched_labels(nodes, texts, reference)
    labeled = [(mapping.get(a), mapping.get(b)) for a, b in pairs]
    metrics['reversed'] = sum((a, b) not in expected and (b, a) in expected for a, b in labeled)
    metrics['extra'] = metrics['predicted'] - metrics['hits']
    metrics['missed'] = metrics['reference'] - metrics['hits']
    return metrics


def summarize(rows):
    output = {}
    for method in METHODS:
        metrics = [r[method] for r in rows]
        totals = {key: sum(m[key] for m in metrics) for key in
                  ('hits', 'predicted', 'reference', 'extra', 'missed', 'reversed')}
        totals['precision'] = totals['hits'] / max(1, totals['predicted'])
        totals['recall'] = totals['hits'] / max(1, totals['reference'])
        totals['mean_f1'] = fmean(m['f1'] for m in metrics)
        output[method] = totals
    return output


def score():
    manifest = DATA / 'samples.json'
    samples = read(manifest)['samples']
    artifacts = {stage: read(DATA / f'{stage}.json') for stage in ('boxes', 'labels', 'routes')}
    for stage, artifact in artifacts.items():
        _, _, settings = study_inputs(stage)
        if artifact['settings'] != settings or set(artifact['diagrams']) != {s['id'] for s in samples}:
            raise ValueError(f'Stale or incomplete {stage} artifact.')
    rows = []
    for s in samples:
        key = s['id']
        nodes, texts, record = [artifacts[k]['diagrams'][key] for k in ('boxes', 'labels', 'routes')]
        reference = reference_graph(read_triples(case_path(s, 'triples')))
        scores = {method: edge_counts(nodes, all_routes(record, method), texts, reference) for method in METHODS}
        rows.append(dict(id=key, renderer=s['renderer'], difficulty=s['difficulty'], **scores))
    groups = {renderer: summarize([r for r in rows if r['renderer'] == renderer])
              for renderer in sorted({r['renderer'] for r in rows})}
    groups['all'] = summarize(rows)
    publish(DATA / 'flowgen-report.json', dict(groups=groups, diagrams=rows,
            hashes={stage: file_hash(DATA / f'{stage}.json') for stage in artifacts}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('boxes', 'labels', 'routes', 'score'))
    action = parser.parse_args().action
    if action == 'score':
        score()
    else:
        build(action)


if __name__ == '__main__':
    main()
