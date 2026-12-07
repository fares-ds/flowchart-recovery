"""Preselect a disjoint FlowGen test panel and freeze screenshot-only graphs before OCR comparison."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'data' / 'arrow-heads'))
import fetch_sample as previous
from flowgen_study import read_triples
from screenshot_recovery import recover

upstream = previous.upstream
SEED = 'flowgen-crop-ocr-v1'
SAMPLES = HERE / 'confirmation-samples.json'
GRAPHS = HERE / 'confirmation-graphs.json'


def save(path, data):
    upstream.atomic_write(path, (json.dumps(data, indent=2, ensure_ascii=False) + '\n').encode())


def exclusions():
    used, _ = previous.existing_studies()
    # Notebook 04 excluded the previous 480 study and eight teaching diagrams.
    # Reserve its additional 60 test graphs as well, ignoring node names.
    for s in json.loads(previous.MANIFEST.read_text())['samples']:
        used.add(s, read_triples(upstream.CACHE / s['triples']))
    return used


def select():
    used = exclusions()
    rows = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        strata = pool.map(upstream.group_candidates, previous.GROUPS)
        for group, candidates in zip(previous.GROUPS, strata, strict=True):
            ranked = sorted(candidates, key=lambda c: upstream.checksum(f'{SEED}:{c[0]}'.encode()))
            for candidate in ranked:
                if candidate[0] in used.stems:
                    continue
                row = upstream.fetch_candidate(candidate, group)
                if used.add(row, read_triples(upstream.CACHE / row['triples'])):
                    rows.append(row)
                    break
            else:
                raise ValueError(f'No disjoint graph for {group}')
    return dict(dataset_url=upstream.DATASET, revision=upstream.REVISION, seed=SEED,
                exclusion_manifests=[str(p.relative_to(ROOT)) for p in
                                     (upstream.TEACHING / 'manifest.json', upstream.MANIFEST, previous.MANIFEST)],
                samples=rows)


def verify(manifest, download):
    if (manifest['dataset_url'], manifest['revision'], manifest['seed']) != (upstream.DATASET, upstream.REVISION, SEED):
        raise ValueError('Unexpected confirmation source or sampling seed')
    rows = manifest['samples']
    counts = Counter((s['split'], s['renderer'], s['difficulty']) for s in rows)
    if counts != {group: 1 for group in previous.GROUPS} or len({s['id'] for s in rows}) != len(rows):
        raise ValueError('Expected one distinct clean test diagram per renderer and difficulty')
    for s in rows:
        for key in ('image', 'triples'):
            previous.verify_file(s, key, download)


def freeze(rows):
    result = []
    for s in rows:
        graph = recover(upstream.CACHE / s['image'], detector='fork-geometry', tracer='connectors')
        if graph['image']['sha256'] != s['image_sha256']:
            raise ValueError(f"Different image for {s['id']}")
        nodes = [{k: n[k] for k in ('id', 'box', 'label')} for n in graph['nodes']]
        edges = [[e['source'], e['target']] for e in graph['edges']]
        result.append(dict(id=s['id'], renderer=s['renderer'], difficulty=s['difficulty'],
                           image_sha256=s['image_sha256'], candidate=dict(nodes=nodes, edges=edges)))
    dependencies = ('fork_geometry.py', 'screenshot_geometry.py', 'screenshot_recovery.py', 'connector_tracing.py',
                    'head_tracing.py', 'arrow_tracing.py')
    hashes = {f: upstream.checksum((ROOT / 'notebooks' / f).read_bytes()) for f in dependencies}
    return dict(split='confirmation', manifest_sha256=upstream.checksum(SAMPLES.read_bytes()),
                detector='fork-geometry', tracer='connectors', code_sha256=hashes,
                tesseract=subprocess.check_output(['tesseract', '--version'], text=True).splitlines()[0],
                diagrams=result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('select', 'fetch', 'verify', 'freeze'))
    action = parser.parse_args().action
    if action == 'select':
        panel = select()
        verify(panel, download=False)
        save(SAMPLES, panel)
    else:
        panel = json.loads(SAMPLES.read_text())
        verify(panel, download=action == 'fetch')
        if action == 'freeze':
            save(GRAPHS, freeze(panel['samples']))
    print(f"{action}: {len(panel['samples'])} confirmation diagrams")
