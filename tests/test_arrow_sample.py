import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data" / "arrow-heads"))
from fetch_sample import Exclusions


class ArrowSampleTest(unittest.TestCase):
    def test_renaming_recaptions_and_parallel_labels_are_one_graph(self):
        seen = Exclusions()
        first = [("A", "yes", "B"), ("A", "no", "C"), ("C", "partOf", "Group")]
        renamed = [("Root", "connectedTo", "X"), ("Root", "maybe", "Y"), ("Root", "again", "Y")]
        self.assertTrue(seen.add({"source_stem": "first", "image_sha256": "one"}, first))
        self.assertFalse(seen.add({"source_stem": "second", "image_sha256": "two"}, renamed))

    def test_equal_degree_sequences_do_not_exclude_different_graphs(self):
        seen = Exclusions()
        cycle = [(str(i), "connectedTo", str((i + 1) % 6)) for i in range(6)]
        triangles = [(str(i), "connectedTo", str((i // 3) * 3 + (i + 1) % 3)) for i in range(6)]
        self.assertTrue(seen.add({"source_stem": "first", "image_sha256": "one"}, cycle))
        self.assertTrue(seen.add({"source_stem": "second", "image_sha256": "two"}, triangles))
