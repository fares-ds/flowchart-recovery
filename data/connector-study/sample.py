"""Select, fetch or verify notebook 10's balanced FlowGen clean-test panel."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / 'arrow-heads'))
import fetch_sample as prior
from flowgen_study import read_triples

upstream = prior.upstream
SEED = 'flowgen-connector-tracing-v1'
SAMPLES = HERE / 'samples.json'
CROP_STUDY = HERE.parent / 'crop-ocr-study' / 'confirmation-samples.json'
EXCLUDED = [upstream.TEACHING / 'manifest.json', upstream.MANIFEST, prior.MANIFEST, CROP_STUDY]
PER_GROUP = 5


def exclusions(download):
    used, _ = prior.existing_studies()  # Eight teaching diagrams and the 480-image study.
    rows = []
    for path, size in ((prior.MANIFEST, 60), (CROP_STUDY, 12)):
        panel = json.loads(path.read_text())
        if len(panel['samples']) != size or panel['revision'] != upstream.REVISION:
            raise ValueError(f'Unexpected prior study: {path}')
        rows.extend(panel['samples'])

    def prior_reference(row):
        prior.verify_file(row, 'triples', download)
        return read_triples(upstream.CACHE / row['triples'])

    with ThreadPoolExecutor(max_workers=8) as workers:
        for row, triples in zip(rows, workers.map(prior_reference, rows), strict=True):
            used.add(row, triples)
    return used


def select():
    used = exclusions(download=True)
    result = []
    with ThreadPoolExecutor(max_workers=8) as workers:
        groups = prior.GROUPS
        for group, candidates in zip(groups, workers.map(upstream.group_candidates, groups), strict=True):
            ranked = sorted(candidates, key=lambda c: upstream.checksum(f'{SEED}:{c[0]}'.encode()))
            available = (candidate for candidate in ranked if candidate[0] not in used.stems)
            chosen = []
            while len(chosen) < PER_GROUP:
                batch = list(islice(available, PER_GROUP - len(chosen)))
                if not batch:
                    raise ValueError(f'Insufficient distinct graphs for {group}')
                for row in workers.map(upstream.fetch_candidate, batch, [group] * len(batch)):
                    if used.add(row, read_triples(upstream.CACHE / row['triples'])):
                        chosen.append(row)
            result.extend(chosen)
            print(f'{group[1]} / {group[2]}: {len(chosen)} selected', flush=True)
    return dict(dataset_url=upstream.DATASET, revision=upstream.REVISION, seed=SEED,
                exclusion_manifests=[str(p.relative_to(ROOT)) for p in EXCLUDED], samples=result)


def verify(manifest, download):
    if (manifest['dataset_url'], manifest['revision'], manifest['seed']) != (upstream.DATASET, upstream.REVISION, SEED):
        raise ValueError('Unexpected source revision or sampling seed')
    if manifest['exclusion_manifests'] != [str(p.relative_to(ROOT)) for p in EXCLUDED]:
        raise ValueError('Unexpected exclusion manifests')
    rows = manifest['samples']
    if Counter((r['split'], r['renderer'], r['difficulty']) for r in rows) != {g: PER_GROUP for g in prior.GROUPS}:
        raise ValueError('Expected five diagrams per clean-test renderer and difficulty')
    used = exclusions(download)

    def checked_reference(row):
        stem, renderer = row['id'], row['renderer']
        folder = f"test/{renderer}/graph_{row['difficulty']}"
        if (not re.fullmatch(rf'{folder}/{renderer}_\d+', stem) or stem != row['source_stem']
                or row['image'] != stem + '.png' or row['triples'] != stem + '.txt'):
            raise ValueError(f'Invalid upstream paths: {stem}')
        prior.verify_file(row, 'image', download)
        blob = prior.verify_file(row, 'triples', download)
        if upstream.graph_signature(blob) != row['graph_sha256']:
            raise ValueError(f'Reference fingerprint mismatch: {stem}')
        return read_triples(upstream.CACHE / row['triples'])

    with ThreadPoolExecutor(max_workers=8) as workers:
        for row, triples in zip(rows, workers.map(checked_reference, rows), strict=True):
            if not used.add(row, triples):
                raise ValueError(f"Duplicate ID, image or isomorphic graph: {row['id']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['select', 'fetch', 'verify'])
    action = parser.parse_args().action
    if action == 'select':
        panel = select()
        verify(panel, download=False)
        upstream.atomic_write(SAMPLES, (json.dumps(panel, indent=2) + '\n').encode())
    else:
        panel = json.loads(SAMPLES.read_text())
        verify(panel, download=action == 'fetch')
    print('Verified 60 diagrams across 12 strata, disjoint from all 560 prior FlowGen diagrams.')


if __name__ == '__main__':
    main()
