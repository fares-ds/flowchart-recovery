from hashlib import sha256
import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'notebooks'))
from fork_cases import DATA, FEATURES, VARIANTS, make_graph


class ForkCasesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cases = json.loads((DATA/'manifest.json').read_text())['cases']
        cls.cases = {case['id']: case for case in cases}
        assert len(cls.cases) == len(cases)

    def test_paired_interventions(self):
        self.assertEqual(len(self.cases), 40)
        self.assertEqual(len({c['image_sha256'] for c in self.cases.values()}), 40)
        for feature in FEATURES:
            for seed in range(4):
                pair = f'fresh-{feature}-{seed:02d}'
                control, treatment = (self.cases[f'{pair}-{variant}'] for variant in VARIANTS)
                for key in ('width', 'height', 'pair_id', 'probe_nodes'):
                    self.assertEqual(control[key], treatment[key])
                for case in (control, treatment):
                    dot, _, _, probe = make_graph(feature, seed, case['variant'])
                    self.assertEqual(sha256(dot.encode()).hexdigest(), case['dot_sha256'])
                    self.assertEqual(case['probe_nodes'], probe)
                    self.assertEqual(len(case['nodes']), 10)
                    self.assertEqual(sum(e['changed'] for e in case['edges']), 2)
                nodes = {n['id']: n for n in control['nodes']}
                after = {n['id']: n for n in treatment['nodes']}
                edges = {(e['source'], e['target']): e for e in control['edges']}
                edited = {(e['source'], e['target']): e for e in treatment['edges']}
                if feature == 'blank':
                    self.assertEqual(edges, edited)
                    self.assertTrue(nodes['n1']['label'])
                    self.assertEqual(after['n1']['label'], '')
                    self.assertEqual(nodes | {'n1': nodes['n1'] | dict(label='')}, after)
                elif feature == 'adjacent':
                    self.assertEqual(edges.keys(), edited.keys())
                    def distance(mapping):
                        a, b = mapping['n1']['box'], mapping['n2']['box']
                        return max(b[0]-a[2], a[0]-b[2], b[1]-a[3], a[1]-b[3])
                    self.assertGreater(distance(nodes) - distance(after), 20)
                    self.assertGreater(distance(after), 0)
                    for key in nodes.keys() - {'n1', 'n2'}:
                        self.assertEqual(nodes[key], after[key])
                else:
                    self.assertEqual(nodes, after)
                    self.assertEqual({key: edited[key] for key in edges}, edges)
                    extra = {'fork': ('n1', 'n2'), 'merge': ('n2', 'n1'), 'cycle': ('n3', 'n0')}[feature]
                    self.assertEqual(edited.keys() - edges.keys(), {extra})
                    if feature == 'cycle':
                        self.assertEqual(after['n4']['label'], '')
                        self.assertTrue({('n0', 'n1'), ('n1', 'n2'), ('n2', 'n3'), ('n3', 'n0')} <= edited.keys())

    def test_png_geometry_and_visible_blank_nodes(self):
        for case in self.cases.values():
            file = DATA / case['image']
            self.assertEqual(sha256(file.read_bytes()).hexdigest(), case['image_sha256'])
            with Image.open(file) as image:
                self.assertEqual(image.size, (case['width'],case['height']))
                gray = np.asarray(image.convert('L'))
            for node in case['nodes']:
                x, y, r, b = node['box']
                body = gray[y+4:b-4, x+4:r-4]
                if node['label']:
                    self.assertGreater((body < 170).sum(), 15)
                else:
                    self.assertFalse((body < 170).any())
                    border = gray[y-1:y+2, x+4:r-4]
                    self.assertGreater((border.min(axis=0) < 190).mean(), .95)
            for edge in case['edges']:
                samples = []
                for start, end in zip(edge['path'], edge['path'][1:]):
                    samples.extend(np.linspace(start, end, 1 + math.ceil(math.dist(start, end))))
                x, y = np.rint(samples).astype(int).T
                near = np.minimum.reduce([gray[y+dy, x+dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
                self.assertGreater((near < 180).mean(), .98, case['id'])


if __name__ == '__main__':
    unittest.main()
