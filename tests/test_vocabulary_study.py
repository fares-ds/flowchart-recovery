import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'notebooks'))
import vocabulary_study as study


def metadata(method):
    family, query = method.split('-')
    model, revision = study.MODELS[family]
    prompt = dict(prompt='arrowhead.') if query == 'text' else dict(exemplar=study.EXAMPLE)
    return dict(tile=960, max_stride=800, min_score=.05, merge_iou=.45, model=model,
                revision=revision, **prompt)


class VocabularyScoringTest(unittest.TestCase):
    def test_threshold_counts_equal_score_and_empty_detector(self):
        detections = [{'box': [5, 6, 9, 12], 'score': 0.05}, {'box': [1, 1, 5, 5], 'score': 0.25}]
        self.assertEqual(study._threshold_boxes(detections, .25), [[1, 1, 5, 5]])
        self.assertEqual(study._threshold_boxes(detections, .05), [[1, 1, 5, 5], [5, 6, 9, 12]])
        result = study._score([], [], {('a', 'b')})
        self.assertEqual(result['graph'], dict(actual=1, predicted=0, hits=0, precision=0., recall=0., f1=0.))

    def test_mixed_diagram_size_uses_macro_graph_metrics(self):
        expected = {('a', 'b'), ('b', 'a'), ('c', 'b')}
        one = [{'source': 'a', 'target': 'b'}]
        first = study._score(one, [], {('a', 'b')})
        second = study._score([], [], expected)
        row = study._metric_row('owl-text', .10, 'all', [first, second])
        self.assertEqual((row['hits'], row['predicted'], row['actual']), (1, 1, 4))
        self.assertEqual((row['precision'], row['recall'], row['f1']), (.5, .5, .5))

    def test_saved_routes_key_binds_heads_image_nodes_and_tracer(self):
        sample = {'image_sha256': 'p'}
        nodes = [{'id': 'a', 'box': [0, 0, 10, 15]}]
        detected = [{'box': [1, 1, 5, 5], 'score': .3}]
        key = study._trace_key(sample, nodes, detected, ['code'])
        for args in [(sample, nodes, [], ['code']), (sample, [], detected, ['code']),
                     ({'image_sha256': 'other'}, nodes, detected, ['code']),
                     (sample, nodes, detected, ['changed'])]:
            self.assertNotEqual(study._trace_key(*args), key)

    def test_export_rejects_missing_page_or_out_of_bounds_box(self):
        with TemporaryDirectory() as temp, patch.object(study, 'DATA', Path(temp)):
            sample = {'id':'page', 'image_sha256':'sha'}
            refs = {'page': {'width': 20, 'height': 20}}
            path = study.DATA / 'owl-text.json'
            payload = {'run': 'owl-text', 'images': {}, 'metadata':metadata('owl-text')}
            study.baseline._save(path, payload)
            with self.assertRaisesRegex(ValueError, 'must cover'):
                study._load_detections('owl-text', [sample], refs)
            payload['images']['page'] = dict(size=[20,20], image_sha256='sha', tiles=1,
                                            seconds=0, detections=[])
            study.baseline._save(path, payload)
            detections = study._load_detections('owl-text', [sample], refs)
            self.assertEqual(detections['page']['detections'], [])
            payload['metadata'] = metadata('owl-example')
            study.baseline._save(path, payload)
            with self.assertRaisesRegex(ValueError, 'model revision or query'):
                study._load_detections('owl-text', [sample], refs)
            payload['metadata'] = metadata('owl-text')
            payload['images']['page']['detections'].append(dict(score=.5, box=[0,0,21,5]))
            study.baseline._save(path, payload)
            with self.assertRaisesRegex(ValueError, 'Invalid native detection'):
                study._load_detections('owl-text', [sample], refs)

    def test_three_empty_exports_are_scored_for_all_12_without_raw_pngs(self):
        selected = study.baseline.samples('pilot')
        references = study._references(selected)
        rows = {s['id']: dict(image_sha256=s['image_sha256'], seconds=1, tiles=1, detections=[],
                              size=[references[s['id']]['width'], references[s['id']]['height']])
                for s in selected}
        with TemporaryDirectory() as temp, patch.object(study, 'DATA', Path(temp)), \
                patch.object(study, 'verified_image', return_value=Path('unused')), \
                patch.object(study.baseline, '_review', return_value=None), patch('builtins.print'):
            for method in study.PRIMARY:
                study.baseline._save(study.DATA / f'{method}.json', dict(run=method, images=rows, metadata=metadata(method)))
                study.trace(method)
            result = study.report()
            signed_id = selected[0]['id']
            sample_review = dict(heads=[dict(box=[0, 0, 5, 5])], routes=[])
            with patch.object(study.baseline, '_review', side_effect=lambda s:
                              sample_review if s['id'] == signed_id else None):
                reviewed = study.report()
        self.assertEqual(len(result['detail']),12)
        primary = {r['method']: r for r in result['primary'] if r['renderer'] == 'all'}
        self.assertEqual(primary['C']['hits'],94)
        self.assertEqual(primary['owl-example']['actual'],235)
        self.assertEqual(primary['owl-example']['f1'],0.)
        self.assertEqual(primary['dino-text']['threshold'],.25)
        self.assertEqual(len([r for r in result['sensitivity'] if r['renderer']=='all']),9)
        self.assertEqual(result['head_diagnostics'], [])
        self.assertEqual(len(reviewed['reviews']), 1)
        head_rows = {r['method']: r for r in reviewed['head_diagnostics']}
        self.assertNotIn('A', head_rows)
        self.assertEqual(head_rows['owl-example'], dict(method='owl-example', diagrams=1, hits=0,
                         predicted=0, reference=1, precision=None, recall=0.))

    def test_checked_in_references_reproduce_original_baselines(self):
        selected = study.baseline.samples('pilot')
        references = study._references(selected)
        totals = {'A': [0, 0], 'C': [0, 0]}
        for sample in selected:
            key = sample['id']
            expected = study._expected(references[key], study.pilot_nodes(sample))
            runs = study.baseline._json(study.baseline._record_path(sample))['methods']
            for method in totals:
                scored = study._score(runs[method]['routes'], [], expected)['graph']
                totals[method][0] += scored['hits']
                totals[method][1] += scored['actual']
        self.assertEqual(totals, {'A': [78,235], 'C': [94,235]})
