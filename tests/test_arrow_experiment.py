import sys
import unittest
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'notebooks'))
import arrow_experiment as exp
from arrow_metrics import head_scores, route_scores


def line(source, target, points):
    return dict(source=source, target=target, path=points, stroke_width=1)


class ArrowExperimentTest(unittest.TestCase):
    def test_duplicate_route_and_missing_reference_count_at_both_tolerances(self):
        a = line('a', 'b', [[0, 0], [0, 10]])
        b = line('a', 'b', [[10, 0], [10, 10]])
        geometry = route_scores([a, a], [a, b])
        self.assertEqual((geometry['matched'], geometry['extra'], geometry['missed']), (1, 1, 1))
        for tol in (1, 2):
            self.assertEqual(geometry['tolerance'][tol], dict(precision=.5, recall=.5, f1=.5))

    def test_identical_shape_can_have_wrong_direction(self):
        a = line('a', 'b', [[0, 0], [10, 0], [10, 10]])
        reverse = line('b', 'a', list(reversed(a['path'])))
        self.assertEqual(route_scores([reverse], [a])['tolerance'][1]['f1'], 1)
        self.assertEqual(exp.edge_score([('a', 'b')], [('b', 'a')])['f1'], 0)

    def test_thresholds_and_shortcuts(self):
        a = line('a', 'b', [[0, 0], [100, 0]])
        offset = line('a', 'b', [[0, 2], [100, 2]])
        g = route_scores([offset], [a])
        self.assertEqual([g['tolerance'][i]['f1'] for i in (1, 2)], [0., 1.])
        half = line('a', 'b', [[0, 0], [50, 0]])
        g = route_scores([half], [a])
        self.assertEqual(g['tolerance'][1]['precision'], 1.)
        self.assertLess(g['tolerance'][1]['recall'], .55)

    def test_head_matching_and_empty_detection(self):
        ref = [dict(box=[1, 0, 10, 9]), dict(box=[30, 30, 60, 45])]
        heads = head_scores([ref[0]['box']] * 2, ref)
        self.assertEqual((heads['hits'], heads['predicted'], heads['reference']), (1, 2, 2))
        self.assertEqual(heads['sizes'], {'<12 px': [1, 1], '24+ px': [0, 1]})
        sample = {'split': 'heldout'}
        review = {'nodes': [dict(id='a', label='private', box=[0,0,5,5])], 'heads': []}
        nodes, marks = exp._inputs(sample, review, [])
        self.assertEqual(nodes, [dict(id='a', box=[0,0,5,5])])
        self.assertEqual(marks['B'], marks['C'])
        self.assertNotIn('C', exp._inputs(sample, review, None)[1])
        self.assertEqual(exp._inputs(sample, None, []), (None, {}))

    def test_same_heads_run_through_b_and_c_and_rescore_offline(self):
        with TemporaryDirectory() as folder, ExitStack() as stack:
            root = Path(folder)
            cache = root / 'cache'
            cache.mkdir()
            image = Image.new('RGB', (180,80), 'white')
            pen = ImageDraw.Draw(image)
            pen.rectangle((5,25,35,55), outline='black')
            pen.rectangle((140,25,175,55), outline='black')
            pen.line((35,40,140,40), fill='black')
            pen.polygon([(140,40),(130,35),(130,45)], fill='black')
            image.save(cache / 'page.png')
            (cache / 'page.txt').write_text('<Start, connectedTo, End>\n')
            row = dict(id='test/page', split='heldout', renderer='test', difficulty='easy',
                       image='page.png', triples='page.txt', image_sha256=exp._file_hash(cache/'page.png'),
                       triples_sha256=exp._file_hash(cache/'page.txt'))
            box = [130,35,141,46]
            review = dict(nodes=[dict(id='a',label='Start',box=[5.2,25,36,56]),
                                 dict(id='b',label='End',box=[140,25,176,56])],
                          heads=[dict(id='h',box=box)],
                          routes=[line('a','b',[[35,40],[140,40]])])
            for key, val in [('DATA',root/'out'),('STUDY',root)]:
                stack.enter_context(patch.object(exp,key,val))
            stack.enter_context(patch('arrow_pilot.STUDY',root))
            stack.enter_context(patch.object(exp,'samples',return_value=[row]))
            stack.enter_context(patch.object(exp,'_review',return_value=review))
            stack.enter_context(patch.object(exp,'_boxes',return_value={row['id']:[box]}))
            exp.predict('pilot')
            outputs = exp._json(exp._record_path(row))['methods']
            self.assertEqual(outputs['B']['routes'],outputs['C']['routes'])
            self.assertEqual(len(outputs['B']['routes']),1)
            # Saved predictions and the small text reference suffice for reporting.
            (cache/'page.png').unlink()
            scored = exp.report('pilot')['rows'][0]
            self.assertEqual(scored['graph']['B']['f1'],1)
            self.assertEqual(scored['geometry']['C']['matched'],1)

    def test_detector_export_is_bound_to_worker_and_completed_split(self):
        from arrow_detector.detect import MODEL, REVISION, WEIGHT
        with TemporaryDirectory() as folder, patch.object(exp, 'DETECTOR', Path(folder)), \
             patch.object(exp, 'samples', return_value=[dict(id='g')]):
            worker = exp.DETECTOR / 'detect.py'
            requirements = exp.DETECTOR / 'requirements.txt'
            worker.write_text('settings v1')
            requirements.write_text('packages v1')
            out = exp.DETECTOR / 'pilot-heads.json'
            exp._save(out, {'g': []})
            exp._save(out.with_suffix('.meta.json'), dict(split='pilot', model=MODEL, revision=REVISION,
                      weights_sha256=WEIGHT, output_sha256=exp._file_hash(out),
                      detector_sha256=exp._file_hash(worker), requirements_sha256=exp._file_hash(requirements)))
            self.assertEqual(exp._boxes('pilot'), {'g': []})
            worker.write_text('changed head threshold')
            with self.assertRaisesRegex(ValueError, 'Stale detector'):
                exp._boxes('pilot')

    def test_unreviewed_holdout_withholds_all_rows(self):
        selected = [dict(id=f'fresh-{i}') for i in range(60)]
        with patch.object(exp, 'samples', return_value=selected), patch.object(exp, '_review', return_value=None):
            report = exp.report('heldout')
        self.assertFalse(report['complete'])
        self.assertEqual(report['rows'], [])
        self.assertEqual(exp.intervals(report), [])

    def test_paired_bootstrap_uses_each_diagram_for_each_method(self):
        rows = [dict(renderer=r, difficulty=d, graph={m: dict(f1=x) for m,x in zip('ABC', (.25,.75,.5))})
                for r in 'wxyz' for d in '123' for _ in range(5)]
        data = dict(split='heldout', complete=True, rows=rows)
        result = exp.intervals(data)
        self.assertEqual(len(result), 15)
        primary = next(r for r in result if r['renderer']=='all' and r['contrast']=='C − A')
        self.assertEqual((primary['n'],primary['delta'],primary['low'],primary['high']), (60,.25,.25,.25))
        self.assertTrue(all(r['n']==15 for r in result if r['renderer'] != 'all'))

    def test_compacted_path_preserves_turn_and_reversal(self):
        self.assertEqual(exp._compact([(0,0),(0,1),(0,2),(0,1),(0,1),(1,1)]),
                         [[0,0],[0,2],[0,1],[1,1]])
