import hashlib
import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'notebooks'))
from generated_diagrams import DATA, FEATURES, PAIRS, SPLITS, VARIANTS, make_graph


def focal(case):
    return {(edge['source'], edge['target']): edge for edge in case['edges'] if edge['changed']}


def crossings(a, b):
    """Count intersections strictly inside two strokes. Touching endpoints do not qualify."""
    def side(p, q, r):
        return (q[0]-p[0])*(r[1]-p[1]) - (q[1]-p[1])*(r[0]-p[0])
    return sum(side(p,q,r)*side(p,q,s) < 0 and side(r,s,p)*side(r,s,q) < 0
               for p,q in zip(a, a[1:]) for r,s in zip(b, b[1:]))


class GeneratedDiagramsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cases = json.loads((DATA/'manifest.json').read_text())['cases']
        cls.cases = {case['id']: case for case in cases}
        assert len(cases) == len(cls.cases)

    def test_split_and_pairs(self):
        self.assertEqual(len(self.cases), len(SPLITS)*len(FEATURES)*PAIRS*len(VARIANTS))
        sizes = {s: set() for s in SPLITS}
        for split in SPLITS:
            for feature in FEATURES:
                for idx in range(PAIRS):
                    pair = f'{split}-{feature}-{idx:02d}'
                    control, treatment = (self.cases[f'{pair}-{v}'] for v in VARIANTS)
                    for case in (control, treatment):
                        for field, expected in dict(pair_id=pair, split=split, feature=feature).items():
                            self.assertEqual(case[field], expected)
                        dot = make_graph(split, feature, idx, case['variant'])[0]
                        self.assertEqual(hashlib.sha256(dot.encode()).hexdigest(), case['dot_sha256'])
                    sizes[split].add(len(control['nodes']))
                    for key in ('width', 'height', 'nodes'):
                        self.assertEqual(control[key], treatment[key], pair)
                    self.assertNotEqual(control['image_sha256'], treatment['image_sha256'])
                    original, changed = focal(control), focal(treatment)
                    self.assertEqual([e for e in control['edges'] if not e['changed']],
                                     [e for e in treatment['edges'] if not e['changed']])
                    if feature == 'crossing':
                        self.assertEqual(original.keys(), changed.keys())
                        (src, dst), (outer, inner) = original.keys()
                        self.assertEqual(len({src, dst, outer, inner}), 4)
                        self.assertEqual(crossings(*(e['path'] for e in original.values())), 0)
                        self.assertEqual(crossings(*(e['path'] for e in changed.values())), 1)
                        for k in original:
                            def length(path):
                                return sum(math.dist(a,b) for a,b in zip(path, path[1:]))
                            self.assertAlmostEqual(length(original[k]['path']), length(changed[k]['path']), delta=.1)
                    elif feature == 'branch':
                        self.assertEqual(len(original), 1)
                        first, second = changed.values()
                        self.assertEqual(first, next(iter(original.values())))
                        self.assertEqual(first['source'], second['source'])
                        self.assertNotEqual(first['target'], second['target'])
                        self.assertEqual(first['path'][:2], second['path'][:2])
                        self.assertNotEqual(first['path'][2], second['path'][2])
                    else:
                        self.assertEqual(len(original), 1)
                        before, after = next(iter(original.values())), next(iter(changed.values()))
                        self.assertFalse(before['dashed'])
                        self.assertTrue(after['dashed'])
                        self.assertEqual({**before, 'dashed': True}, after)
        self.assertTrue(sizes['dev'].isdisjoint(sizes['test']))

    def test_same_render_pixel_alignment(self):
        for case in self.cases.values():
            file = DATA/case['image']
            self.assertEqual(hashlib.sha256(file.read_bytes()).hexdigest(), case['image_sha256'])
            with Image.open(file) as im:
                self.assertEqual(im.size, (case['width'], case['height']))
                gray = np.asarray(im.convert('L'))
            for node in case['nodes']:
                x, y, u, v = node['box']
                # An empty/missing-font rendering would pass boundary-only checks.
                self.assertGreater((gray[y+4:v-4, x+4:u-4] < 175).sum(), 20)
            for edge in case['edges']:
                x, y, u, v = edge['head_box']
                self.assertLess(gray[y:v, x:u].min(), 170)
                samples = []
                for a, b in zip(edge['path'], edge['path'][1:]):
                    samples.extend(np.linspace(a, b, 1 + math.ceil(math.dist(a,b))))
                x, y = np.rint(samples).astype(int).T
                self.assertGreaterEqual(min(x.min(), y.min()), 1)
                self.assertLess(x.max()+1, case['width'])
                self.assertLess(y.max()+1, case['height'])
                # One-pixel neighborhood absorbs raster rounding and antialiasing.
                near_ink = np.minimum.reduce([gray[y+dy, x+dx] for dy in (-1,0,1) for dx in (-1,0,1)])
                self.assertGreater((near_ink < 180).mean(), .8 if edge['dashed'] else .98, case['id'])


if __name__ == '__main__':
    unittest.main()
