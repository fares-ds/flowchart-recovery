"""Run, freeze, and rescore the local arrowhead experiment in notebook 04."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import fmean
from tempfile import NamedTemporaryFile

import numpy as np

from arrow_metrics import head_scores, route_scores
from arrow_pilot import edge_score, reference_pairs
from arrow_review import load_review, pilot_nodes, review_path, samples as review_samples
from arrow_tracing import trace_arrows
from flowgen_study import BOOTSTRAP_REPEATS, BOOTSTRAP_SEED, ROOT, STUDY

DATA = ROOT / 'data' / 'arrow-heads'
DETECTOR = ROOT / 'notebooks' / 'arrow_detector'
FREEZE = DATA / 'freeze.json'
METHODS = ('A', 'B', 'C')


def _json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def _file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def _save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as f:
        json.dump(value, f, separators=(',', ':'), ensure_ascii=False, allow_nan=False)
        f.write('\n')
    Path(f.name).replace(path)


def samples(split):
    upstream = {'pilot': 'exploration', 'heldout': 'heldout'}[split]
    return [s for s in review_samples() if s['split'] == upstream]


def _review(sample):
    if review_path(sample).is_file():
        review = load_review(sample)
        if review['status'] == 'reviewed':
            return review
    return None


def _nodes(sample, review):
    if sample['split'] == 'exploration':
        return pilot_nodes(sample)
    return review['nodes'] if review else None


def _boxes(split):
    from arrow_detector.detect import MODEL, REVISION, WEIGHT
    path = DETECTOR / f'{split}-heads.json'
    if not path.is_file():
        return {}
    metadata_path = path.with_suffix('.meta.json')
    if not metadata_path.is_file():
        raise ValueError(f'Missing provenance for {path.name}. Rerun the local detector on {split}.')
    metadata = _json(metadata_path)
    # Read the bytes once: a partially updated pair cannot be attributed to this run.
    raw = path.read_bytes()
    verified = dict(split=split, model=MODEL, revision=REVISION, weights_sha256=WEIGHT,
                    detector_sha256=_file_hash(DETECTOR / 'detect.py'),
                    requirements_sha256=_file_hash(DETECTOR / 'requirements.txt'),
                    output_sha256=sha256(raw).hexdigest())
    if any(metadata.get(k) != v for k, v in verified.items()):
        raise ValueError(f'Stale detector results. Rerun the local detector on {split}.')
    detections = json.loads(raw)
    if set(detections) != {s['id'] for s in samples(split)}:
        raise ValueError(f'YOLO results do not cover the complete {split} manifest.')
    return detections


def _settings():
    folder = ROOT / 'notebooks'
    # Include the model worker and its pinned dependencies even though it runs in a separate environment.
    files = [folder / 'arrow_tracing.py', folder / 'head_tracing.py',
             DETECTOR / 'detect.py', *sorted(DETECTOR.glob('requirements*.txt'))]
    return {str(p.relative_to(ROOT)): _file_hash(p) for p in files if p.is_file()}


def _method_key(method, sample, nodes, marks, settings):
    if method == 'A':
        files = {'baseline': settings['notebooks/arrow_tracing.py']}
    elif method == 'B':
        files = {k: v for k, v in settings.items() if 'arrow_detector/' not in k}
    else:
        files = settings
    return _digest([method, sample['image_sha256'], nodes, marks, files])


def _record_path(sample):
    return DATA / 'predictions' / (sample['id'] + '.json')


def _compact(path):
    """Remove only collinear forward vertices; retain the exact shape and direction."""
    out = []
    for x, y in path:
        pt = [int(x) if float(x).is_integer() else float(x), int(y) if float(y).is_integer() else float(y)]
        if out and out[-1] == pt:
            continue
        if len(out) >= 2:
            a, b = out[-2:]
            dx, dy = b[0]-a[0], b[1]-a[1]
            ex, ey = pt[0]-b[0], pt[1]-b[1]
            if dx*ey == dy*ex and dx*ex + dy*ey > 0:
                out.pop()
        out.append(pt)
    return out


def _inputs(sample, review, detected):
    nodes = _nodes(sample, review)
    if nodes is None:
        return None, {}
    anonymous = []
    for node in nodes:
        x0, y0, x1, y1 = node['box']
        anonymous.append(dict(id=node['id'], box=[math.floor(x0), math.floor(y0),
                                                  math.ceil(x1), math.ceil(y1)]))
    marks = {'A': None}
    if review:
        marks['B'] = [h['box'] for h in review['heads']]
    if detected is not None:  # An empty list is a valid zero-detection result.
        marks['C'] = detected
    return anonymous, marks


def predict(split):
    if split == 'heldout':
        require_freeze()
    detected, settings = _boxes(split), _settings()
    counts = Counter()
    for sample in samples(split):
        key = sample['id']
        review = _review(sample)
        nodes, marks = _inputs(sample, review, detected.get(key))
        if not marks:
            continue
        path = _record_path(sample)
        record = _json(path) if path.exists() else {'id': key, 'methods': {}}
        image = STUDY / 'cache' / sample['image']
        if _file_hash(image) != sample['image_sha256']:
            raise ValueError(f'Image checksum mismatch for {key}')
        for method, boxes in marks.items():
            signature = _method_key(method, sample, nodes, boxes, settings)
            if record['methods'].get(method, {}).get('inputs') != signature:
                if method == 'A':
                    routes = [dict(source=a, target=b, path=p) for (a, b), p in trace_arrows(image, nodes).items()]
                else:
                    from head_tracing import trace_from_heads
                    routes = trace_from_heads(image, nodes, boxes)
                record['methods'][method] = dict(inputs=signature, routes=[
                    dict(source=r['source'], target=r['target'], path=_compact(r['path'])) for r in routes])
                _save(path, record)
            counts[method] += 1
    print(f'{split} predictions available: ' + ', '.join(f'{m} {counts[m]}' for m in METHODS))


def _freeze_payload():
    pilot_reviews = {}
    for row in samples('pilot'):
        review = _review(row)
        if review is None:
            raise ValueError('Freeze requires human sign-off on all 12 pilot diagrams.')
        pilot_reviews[row['id']] = _digest(review)
    if not (DETECTOR / 'pilot-heads.json').is_file():
        raise ValueError('Run the pinned detector on all 12 pilot images before freezing.')
    files = _settings()
    for name in ('arrow_experiment.py', 'arrow_metrics.py', 'arrow_pilot.py', 'arrow_review.py'):
        files['notebooks/' + name] = _file_hash(ROOT / 'notebooks' / name)
    for name in ('pilot-heads.json', 'pilot-heads.meta.json'):
        files['notebooks/arrow_detector/' + name] = _file_hash(DETECTOR / name)
    files['requirements.txt'] = _file_hash(ROOT / 'requirements.txt')
    files['data/arrow-heads/manifest.json'] = _file_hash(DATA / 'manifest.json')
    return dict(files=files, pilot_reviews=pilot_reviews)


def require_freeze():
    if not FREEZE.is_file():
        raise ValueError('Held-out evaluation opens after pilot review and the freeze command.')
    if _json(FREEZE) != _freeze_payload():
        raise ValueError('The method, pilot annotations, or manifest changed since the freeze.')


def freeze():
    payload = _freeze_payload()
    if FREEZE.exists():
        require_freeze()
        return
    predict('pilot')
    pilot = report('pilot')
    if any(row['graph'].keys() != set(METHODS) for row in pilot['rows']):
        raise ValueError('Freeze requires all three pilot conditions.')
    if not baseline_reproduced(pilot):
        raise ValueError('The frozen baseline failed its 78/235 pilot reproduction check.')
    _save(FREEZE, payload)


def report(split):
    selected = samples(split)
    reviews = {s['id']: _review(s) for s in selected}
    signed = sum(r is not None for r in reviews.values())
    result = dict(split=split, total=len(selected), signed=signed, rows=[], complete=False)
    if split == 'heldout':
        if signed != 60 or not FREEZE.is_file():
            return result
        require_freeze()
    detected, settings = _boxes(split), _settings()
    for sample in selected:
        key = sample['id']
        review = reviews[key]
        nodes, marks = _inputs(sample, review, detected.get(key))
        path = _record_path(sample)
        record = _json(path)['methods'] if path.exists() else {}
        current = {m: record[m]['routes'] for m in marks if m in record and
                   record[m]['inputs'] == _method_key(m, sample, nodes, marks[m], settings)}
        if split == 'heldout' and current.keys() != set(METHODS):
            result['rows'] = []
            return result
        graph, geometry = {}, {}
        if current:
            expected = reference_pairs(dict(sample=sample, nodes=_nodes(sample, review)))
            for m, routes in current.items():
                graph[m] = edge_score(expected, [(r['source'], r['target']) for r in routes])
                if review:
                    geometry[m] = route_scores(routes, review['routes'])
        heads = head_scores(detected[key], review['heads']) if review and key in detected else None
        result['rows'].append(dict(id=key, renderer=sample['renderer'], difficulty=sample['difficulty'],
                                   graph=graph, geometry=geometry, heads=heads))
    result['complete'] = signed == len(selected) and all(r['graph'].keys() == set(METHODS) for r in result['rows'])
    return result


def baseline_reproduced(pilot):
    scores = [r['graph']['A'] for r in pilot['rows'] if 'A' in r['graph']]
    return len(scores) == 12 and (sum(s['hits'] for s in scores), sum(s['actual'] for s in scores)) == (78, 235)


def summary(study):
    groups = defaultdict(list)
    for row in study['rows']:
        for scope in ('all', row['renderer']):
            for m, score in row['graph'].items():
                groups[scope, m].append(score)
    return [dict(renderer=r, method=m, n=len(scores), **{k: fmean(s[k] for s in scores)
                 for k in ('precision', 'recall', 'f1')}) for (r, m), scores in sorted(groups.items())]


def intervals(study):
    if study['split'] != 'heldout' or not study['complete']:
        return []
    groups = defaultdict(lambda: defaultdict(list))
    for row in study['rows']:
        for scope in ('all', row['renderer']):
            groups[scope][row['renderer'], row['difficulty']].append(row['graph'])
    results = []
    for scope, strata in sorted(groups.items()):
        for left, right in [('C', 'A'), ('B', 'A'), ('B', 'C')]:
            rng = np.random.default_rng(BOOTSTRAP_SEED)
            boot = np.zeros(BOOTSTRAP_REPEATS)
            delta, total = 0., 0
            for _, group in sorted(strata.items()):
                diffs = np.array([g[left]['f1'] - g[right]['f1'] for g in group])
                boot += rng.choice(diffs, size=(BOOTSTRAP_REPEATS, len(diffs))).sum(axis=1)
                delta += float(diffs.sum())
                total += len(diffs)
            low, high = np.quantile(boot/total, [0.025, 0.975])
            results.append(dict(renderer=scope, contrast=f'{left} − {right}', n=total, delta=delta/total,
                                low=float(low), high=float(high)))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('pilot', 'freeze', 'verify-freeze', 'heldout', 'report'))
    action = parser.parse_args().action
    try:
        if action in ('pilot', 'heldout'):
            predict(action)
        elif action == 'freeze':
            freeze()
        elif action == 'verify-freeze':
            require_freeze()
        else:
            for split in ('pilot', 'heldout'):
                study = report(split)
                print(f"{split}: {study['signed']}/{study['total']} signed")
                for row in summary(study):
                    print(f"  {row['renderer']:8} {row['method']}  n={row['n']:2}  "
                          f"precision {row['precision']:.1%}  recall {row['recall']:.1%}  F1 {row['f1']:.1%}")
                for row in intervals(study):
                    print(f"  {row['renderer']:8} {row['contrast']}  {row['delta']:+.1%}  "
                          f"95% interval [{row['low']:+.1%}, {row['high']:+.1%}]")
    except (ValueError, OSError) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    main()
