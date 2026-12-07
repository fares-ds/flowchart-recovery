"""Review lifecycle, editor-coordinate conventions, and independent geometry checks."""

import copy
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "notebooks"))
import arrow_review as review
import arrow_review_layout as layout


class ReviewTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name, value in (("CACHE", self.root), ("STORE", self.root/"study")):
            ctx = patch.object(review, name, value)
            ctx.start()
            self.addCleanup(ctx.stop)
        image = self.root / "image.png"
        Image.new("RGB", (100, 40), "white").save(image)
        txt = self.root / "graph.txt"
        txt.write_text("<A, connectedTo, B>\n")
        self.sample = dict(id="test/graphviz/graph_easy/example",renderer="graphviz",image="image.png",
                           image_sha256=sha256(image.read_bytes()).hexdigest(),triples="graph.txt",
                           triples_sha256=sha256(txt.read_bytes()).hexdigest())
        self.payload = dict(action="save",revision=0,notes="",
                            nodes=[dict(id="n1",label="A",box=[0,10,15,31]),
                                   dict(id="n2",label="B",box=[85,10,100,31])],
                            heads=[dict(id="h1",box=[78,14,85,25])],
                            routes=[dict(id="r1",source="n1",target="n2",head="h1",stroke_width=2,
                                         path=[[14,20],[83,20]],tags=[])])

    def test_edit_signoff_reopen_and_concurrent_save(self):
        unsaved = review.load_review(self.sample)
        self.assertEqual(unsaved["status"], "draft")
        self.assertFalse(review.review_path(self.sample).exists())
        draft = review.update_review(self.sample, self.payload)
        self.assertEqual(draft["revision"], 1)
        with self.assertRaises(review.StaleReview):
            review.update_review(self.sample, self.payload)
        request = dict(self.payload,revision=1,action="signoff",reviewer="Test reviewer")
        with self.assertRaisesRegex(ValueError, "confirm"):
            review.update_review(self.sample,request)
        signed = review.update_review(self.sample, dict(request, confirmed=True))
        self.assertEqual(signed, review.load_review(self.sample))
        with self.assertRaisesRegex(ValueError, "Reopen"):
            review.update_review(self.sample, dict(self.payload, revision=2))
        opened = review.update_review(self.sample, dict(action="reopen",revision=2))
        self.assertEqual((opened["status"],opened["reviewer"],opened["reviewed_at"]),("draft","",None))

    def test_signed_input_and_png_integrity(self):
        signed = review.update_review(self.sample, dict(self.payload,action="signoff",
                                                       reviewer="Test reviewer",confirmed=True))
        path = review.review_path(self.sample)
        for field, invalid in (("reviewer",""),("height",39),("reviewed_at","invalid"),
                               ("image_sha256","mismatch"),("routes",[])):
            review.write_json(path, dict(signed,**{field:invalid}))
            with self.assertRaises(ValueError):
                review.load_review(self.sample)

    def test_shared_heads_parallel_paths_and_bad_references(self):
        payload = copy.deepcopy(self.payload)
        payload["routes"].append(dict(payload["routes"][0],id="r2",tags=["shared"]))
        doc = review.update_review(self.sample,payload)
        self.assertEqual(len(doc["routes"]),2)
        bad = dict(payload,revision=1,heads=[dict(id="h1",box=[5,5,105,9])])
        with self.assertRaisesRegex(ValueError,"Invalid box"):
            review.update_review(self.sample,bad)
        with self.assertRaisesRegex(ValueError,"head"):
            review.update_review(self.sample, dict(payload,revision=1,heads=[]))
        with self.assertRaisesRegex(ValueError,"label"):
            nodes = [*payload["nodes"][:1],dict(payload["nodes"][1],label="X")]
            review.update_review(self.sample, dict(payload,revision=1,action="signoff",nodes=nodes))

    def test_support_uses_pixels_and_source_geometry(self):
        nodes = [dict(id="n1",label="A",box=[0,10,15,31]),dict(id="n2",label="B",box=[85,10,100,31])]
        first = dict(_gvid=0,label="A",pos="7.5,20",width=str(15/72),height=str(21/72))
        last = dict(first,_gvid=1,label="B",pos="92.5,20")
        edge = dict(tail=0,head=1,_draw_=[dict(op="b",points=[[15,20],[34,20],[60,20],[78,20]])],
                    _hdraw_=[dict(op="P",points=[[78,23],[85,20],[78,17]])])
        source = dict(bb="0,0,100,40",objects=[first,last],edges=[edge])
        rgb = np.full((40,100,3),255,np.uint8)
        self.assertFalse(layout.extract(source,rgb,nodes,{"A","B"})[1])
        rgb[19:22,14:85] = 0
        rgb[17:24,77:80] = 0
        _,heads,routes = layout.extract(source,rgb,nodes,{"A","B"})
        self.assertEqual(len(heads),1)
        self.assertEqual((routes[0]["source"],routes[0]["target"]),("n1","n2"))


if __name__ == "__main__":
    unittest.main()
