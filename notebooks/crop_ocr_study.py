"""Compare local OCR engines with identical prepared node crops and frozen graph edges."""
import argparse
from collections import defaultdict
import json
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from arrow_detector.detect import publish, selected
from flowgen_study import ROOT, STUDY, graph_reference, normalize, read_triples
from screenshot_recovery import _prepare_crop, _read_nodes
from screenshot_study import file_hash, metrics, summarize


DATA = ROOT / 'data' / 'crop-ocr-study'


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def sources(split):
    if split == 'pilot':
        graphs = ROOT / 'data' / 'fork-study' / 'results' / 'flowgen-pilot.json'
        return selected('pilot'), graphs
    return read(DATA / 'confirmation-samples.json')['samples'], DATA / 'confirmation-graphs.json'


def save_crops(image, nodes, destination):
    gray = np.asarray(image.convert('L'))
    destination.mkdir(exist_ok=True, parents=True)
    prepared = []
    for i, node in enumerate(nodes):
        x, y, u, v = node['box']
        if not (0 <= x < u <= image.width and 0 <= y < v <= image.height):
            raise ValueError(f'Node box outside source image: {node}')
        path = destination / f'{i:03d}.png'
        _prepare_crop(gray[y:v, x:u]).save(path)
        prepared.append(dict(id=node['id'], box=node['box'], crop=str(path.relative_to(DATA)),
                             crop_sha256=file_hash(path)))
    return prepared


def prepare(split):
    samples, path = sources(split)
    graphs = read(path)['diagrams']
    by_id = {d['id']: d for d in graphs}
    if set(by_id) != {s['id'] for s in samples} or len(by_id) != len(graphs):
        raise ValueError('Sample and frozen graph IDs differ.')
    diagrams = []
    for sample in samples:
        key = sample['id']
        src = STUDY / 'cache' / sample['image']
        saved = by_id[key]
        if file_hash(src) != sample['image_sha256'] or saved['image_sha256'] != sample['image_sha256']:
            raise ValueError(f'Screenshot checksum differs, {key}.')
        graph = saved['candidate']
        with Image.open(src) as raw:
            rgba = raw.convert('RGBA')
            white = Image.new('RGBA', rgba.size, 'white')
            white.alpha_composite(rgba)
            image = white.convert('RGB')
        nodes = save_crops(image, graph['nodes'], DATA / 'crops' / key)
        # Notebook 08 writes the same prepared PNG bytes to temporary files for its multipage TSV.
        start = perf_counter()
        readings = _read_nodes(image, graph['nodes'])
        for crop, old, text in zip(nodes, graph['nodes'], readings, strict=True):
            crop['tesseract'] = ' '.join(text.split())
            if crop['tesseract'] != old['label']:
                raise ValueError(f'Tesseract baseline differs from frozen text on {key}/{old["id"]}.')
        diagrams.append(dict(id=key, renderer=sample['renderer'], difficulty=sample['difficulty'],
                             image=sample['image'], image_sha256=sample['image_sha256'], triples=sample['triples'],
                             triples_sha256=sample['triples_sha256'], nodes=nodes, edges=graph['edges']))
        print(f'{key}: verified {len(nodes)} crops ({perf_counter() - start:.1f}s)', flush=True)
    settings = dict(tesseract=subprocess.check_output(['tesseract', '--version'], text=True).splitlines()[0],
                    language='eng', psm=6, dpi=300, graph_sha256=file_hash(path),
                    screenshot_recovery_sha256=file_hash(ROOT / 'notebooks' / 'screenshot_recovery.py'))
    result = dict(split=split, settings=settings, diagrams=diagrams)
    publish(DATA / f'{split}-manifest.json', result)
    return result


def reference_graph(triples):
    labels, edges, _ = graph_reference(triples)
    return dict(labels=sorted({normalize(n) for n in labels}),
                edges=sorted({(normalize(a), normalize(b)) for a, _, b in edges}))


def evaluate_labels(nodes, edges, texts, reference):
    """Label-only re-score. Keep the first detection of duplicate text, as in notebook 08."""
    ids = [n['id'] for n in nodes]
    if len(set(ids)) != len(ids) or set(texts) != set(ids):
        raise ValueError('OCR responses must cover every unique frozen node ID.')
    expected_labels = set(reference['labels'])
    expected_edges = set(map(tuple, reference['edges']))
    found, matched = set(), {}
    for key in ids:
        text = normalize(texts[key])
        matched[key] = None
        if text and text in expected_labels and text not in found:
            matched[key] = text
            found.add(text)
    predicted = set(map(tuple, edges))
    if any(a not in matched or b not in matched for a, b in predicted):
        raise ValueError('A frozen edge references an unknown node.')
    available = {(a, b) for a, b in expected_edges if a in found and b in found}
    hits = {(matched[a], matched[b]) for a, b in predicted} & expected_edges
    node = metrics(len(found), len(ids), len(expected_labels))
    edge = metrics(len(hits), len(predicted), len(expected_edges))
    return dict(node=node, edge=edge, reachable=len(available), matched_labels=sorted(found),
                correct_edges=sorted(hits), unreadable_nodes=sum(not t.strip() for t in texts.values()),
                exact=len(found) == len(ids) == len(expected_labels) and len(hits) == len(predicted) == len(expected_edges))


def change(old, new):
    """Reference items gained and lost when replacing Tesseract labels with GLM readings."""
    return dict(gained=sorted(set(new) - set(old)), lost=sorted(set(old) - set(new)))


def paired_summary(diagrams):
    """Descriptive paired percentile intervals, resampling diagrams within renderer."""
    fields = ('node_f1', 'edge_f1', 'reachable', 'correct_edges')
    strata = defaultdict(list)
    for d in diagrams:
        a, b = d['tesseract'], d['glm']
        strata[d['renderer']].append([b['node']['f1']-a['node']['f1'], b['edge']['f1']-a['edge']['f1'],
                                      b['reachable']-a['reachable'], b['edge']['hits']-a['edge']['hits']])
    rng = np.random.default_rng(2026)
    draws = np.zeros((10000, len(fields)))
    total = np.zeros(len(fields))
    for key in sorted(strata):
        values = np.array(strata[key])
        total += values.sum(axis=0)
        indexes = rng.integers(len(values), size=(len(draws), len(values)))
        draws += values[indexes].sum(axis=1)
    lower, upper = np.quantile(draws / len(diagrams), [.025, .975], axis=0)
    return {k: dict(mean=float(total[i]/len(diagrams)), interval_95=[float(lower[i]), float(upper[i])])
            for i, k in enumerate(fields)}


def score_split(split, responses_path=None, pilot_glm=None):
    manifest_path = DATA / f'{split}-manifest.json'
    responses_path = responses_path or DATA / f'{split}-glm.json'
    manifest, responses = read(manifest_path), read(responses_path)
    diagrams = manifest['diagrams']
    by_id = responses['predictions']
    if (responses['split'] != split or manifest['split'] != split or responses['engine'] != 'glm'
            or responses['manifest_sha256'] != file_hash(manifest_path)
            or by_id.keys() != {d['id'] for d in diagrams}):
        raise ValueError('Mismatched GLM response set or crop manifest.')
    if split == 'confirmation':
        pilot = read(pilot_glm or DATA / 'pilot-glm.json')
        if pilot['settings'] != responses['settings']:
            raise ValueError('Confirmation GLM settings must match the pilot for this comparison.')
    _, graph_path = sources(split)
    if file_hash(graph_path) != manifest['settings']['graph_sha256']:
        raise ValueError('Frozen graph digest differs from the crop manifest.')
    graphs = {r['id']: r['candidate'] for r in read(graph_path)['diagrams']}
    # The published, parsed references let a reader rescore local crops offline.
    # The initial publication always reads and verifies the upstream triples.
    saved_references = {}
    if any(not (STUDY / 'cache' / d['triples']).is_file() for d in diagrams):
        bundled = read(DATA / f'{split}-report.json')
        if bundled['manifest_sha256'] != responses['manifest_sha256']:
            raise ValueError('Bundled references belong to a different crop manifest.')
        saved_references = {r['id']: r for r in bundled['diagrams']}
    rows, details = [], []
    for d in diagrams:
        key, readings = d['id'], by_id[d['id']]
        ids = [n['id'] for n in d['nodes']]
        if set(ids) != readings.keys():
            raise ValueError(f'Incomplete crop responses for {key}.')
        old = graphs[key]
        if (d['edges'] != old['edges'] or [(n['id'], n['box']) for n in d['nodes']]
                != [(n['id'], n['box']) for n in old['nodes']]):
            raise ValueError(f'Frozen node order, boxes or directed edges differ for {key}.')
        for n in d['nodes']:
            checksum = n['crop_sha256']
            if file_hash(DATA / n['crop']) != checksum or readings[n['id']]['crop_sha256'] != checksum:
                raise ValueError(f"Different crop bytes for {key}/{n['id']}.")
        reference_path = STUDY / 'cache' / d['triples']
        if reference_path.is_file():
            if file_hash(reference_path) != d['triples_sha256']:
                raise ValueError(f'Publisher reference checksum differs for {key}.')
            reference = reference_graph(read_triples(reference_path))
        else:
            if saved_references[key]['triples_sha256'] != d['triples_sha256']:
                raise ValueError(f'Bundled reference provenance differs for {key}.')
            reference = saved_references[key]['reference']
        result = dict(id=key, renderer=d['renderer'], difficulty=d['difficulty'],
                      triples_sha256=d['triples_sha256'], reference=reference)
        tesseract = {n['id']: n['tesseract'] for n in d['nodes']}
        glm = {i: readout['text'] for i, readout in readings.items()}
        for engine, texts in [('tesseract', tesseract), ('glm', glm)]:
            s = evaluate_labels(d['nodes'], d['edges'], texts, reference)
            result[engine] = s
            rows.append(dict(id=key, renderer=d['renderer'], split=split, method=engine, **s))
        a, b = result['tesseract'], result['glm']
        if split == 'pilot' and (a['node'] != old['node'] or a['edge'] != old['edge']):
            raise ValueError(f'Baseline scores differ from notebook 08 on {key}.')
        result['changes'] = dict(nodes=change(a['matched_labels'], b['matched_labels']),
                                 edges=change(a['correct_edges'], b['correct_edges']))
        result['crops'] = dict(total=len(ids), changed=sum(normalize(glm[i]) != normalize(tesseract[i]) for i in ids),
                               glm_truncated=sum(r['truncated'] for r in readings.values()))
        details.append(result)

    groups = summarize(rows)
    for group in groups:
        group['reachable'] = sum(r['reachable'] for r in rows if r['method'] == group['method']
                                 and group['renderer'] in ('all', r['renderer']))
    changes = {k: {direction: sum(len(d['changes'][k][direction]) for d in details) for direction in ('gained', 'lost')}
               for k in ('nodes', 'edges')}
    paired = paired_summary(details)
    report = dict(split=split, manifest_sha256=file_hash(manifest_path), glm_output_sha256=file_hash(responses_path),
                  paired=paired, changes=changes, groups=groups, diagrams=details)
    if split == 'pilot':
        report['confirmation_trigger'] = (paired['edge_f1']['mean'] > 0
                                          and changes['edges']['gained'] > changes['edges']['lost'])
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'score'])
    parser.add_argument('--split', required=True, choices=('pilot', 'confirmation'))
    parser.add_argument('--glm', type=Path, help='Score another GLM output with the same split and crop hashes.')
    parser.add_argument('--pilot-glm', type=Path, help='Matching pilot output for a confirmation rerun.')
    parser.add_argument('--output', type=Path, help='Write an alternative score report to this file.')
    args = parser.parse_args()
    if args.action == 'prepare' and any((args.glm, args.output, args.pilot_glm)):
        parser.error('The GLM and report paths apply only to score.')
    if args.action == 'prepare':
        prepare(args.split)
    else:
        report = score_split(args.split, args.glm, args.pilot_glm)
        default = (args.glm.with_name(f'{args.glm.stem}-report.json') if args.glm
                   else DATA / f'{args.split}-report.json')
        output = args.output or default
        output.parent.mkdir(parents=True, exist_ok=True)
        publish(output, report)
        for group in report['groups']:
            if group['renderer'] == 'all':
                print(f"{group['method']}: node F1 {group['node']['f1']:.1%}, reachable {group['reachable']}, "
                      f"edge hits {group['edge']['hits']}/{group['edge']['reference']}, F1 {group['edge']['f1']:.1%}")
