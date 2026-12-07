"""Compare both node detectors with the same OCR and connector tracer on the FlowGen benchmark."""
import argparse
from collections import Counter

from arrow_detector.detect import publish, selected
from connector_transfer import paired_change
from flowgen_study import ROOT, STUDY, read_triples
from screenshot_recovery import recover
from screenshot_study import file_hash, score, summarize


OUTPUT = ROOT / 'data' / 'fork-study' / 'results'


def transfer(split):
    rows, diagrams = [], []
    for sample in selected(split):
        image = STUDY / 'cache' / sample['image']
        reference = STUDY / 'cache' / sample['triples']
        if file_hash(image) != sample['image_sha256'] or file_hash(reference) != sample['triples_sha256']:
            raise ValueError(f"Input checksum mismatch on {sample['id']}")
        triples = read_triples(reference)
        info = {k: sample[k] for k in ('id', 'renderer', 'difficulty', 'image_sha256')}
        diagram = dict(info, split=split)
        labels = {}
        for method, detector in [('baseline', 'geometry'), ('candidate', 'fork-geometry')]:
            graph = recover(image, detector=detector, tracer='connectors')
            metrics = score(graph, triples)
            rows.append(dict(info, method=method, split=split, **metrics))
            nodes = [{k: n[k] for k in ('id', 'box', 'label')} for n in graph['nodes']]
            labels[method] = {tuple(n['box']): n['label'] for n in nodes}
            edges = [[e['source'], e['target']] for e in graph['edges']]
            diagram[method] = dict(nodes=nodes, edges=edges, **metrics)
        old, new = labels['baseline'], labels['candidate']
        diagram['box_changes'] = dict(removed=len(old.keys() - new.keys()), added=len(new.keys() - old.keys()),
                                      changed_text=sum(old[b] != new[b] for b in old.keys() & new.keys()))
        diagrams.append(diagram)
    differences = {}
    for metric in ('node', 'edge'):
        differences[metric] = paired_change([
            dict(renderer=d['renderer'], difficulty=d['difficulty'],
                 baseline=d['baseline'][metric], candidate=d['candidate'][metric]) for d in diagrams
        ])
    changes = Counter()
    for d in diagrams:
        changes.update(d['box_changes'])
    scripts = ('fork_geometry.py', 'screenshot_geometry.py', 'screenshot_recovery.py', 'connector_tracing.py',
               'arrow_tracing.py', 'head_tracing.py', 'screenshot_study.py', 'fork_transfer.py', 'connector_transfer.py')
    return dict(split=split, groups=summarize(rows), paired=differences, box_changes=dict(changes), diagrams=diagrams,
                code_sha256={f: file_hash(ROOT / 'notebooks' / f) for f in scripts})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('pilot', 'heldout'), default='heldout')
    args = parser.parse_args()
    report = transfer(args.split)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    publish(OUTPUT / f'flowgen-{args.split}.json', report)
    for row in report['groups']:
        if row['renderer'] == 'all':
            print(f"{row['method']} ({row['diagrams']} diagrams): label F1 {row['node']['f1']:.1%}, "
                  f"edge F1 {row['edge']['f1']:.1%}, {row['edge']['hits']}/{row['edge']['reference']} edges.")
