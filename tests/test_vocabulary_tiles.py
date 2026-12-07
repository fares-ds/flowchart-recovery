import sys
import unittest
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "notebooks"))
from vocabulary_detectors.common import merge_detections, native_detection, pilot_tiles


class VocabularyTilesTest(unittest.TestCase):
    def test_tile_offsets_clip_padding_and_keep_threshold_equality(self):
        window = (800, 27, 1000, 500)
        actual = native_detection(0.05, [-0.5, 0.5, 212.1, 3.2], window)
        self.assertEqual(actual, {"box": [800, 27, 1000, 31], "score": 0.05})
        self.assertIsNone(native_detection(0.049, [0, 0, 5, 5], window))
        self.assertIsNone(native_detection(0.9, [200, 1, 220, 8], window))
        self.assertIsNone(native_detection(0.9, [10, 10, 10, 10], window))

    def test_overlapping_tiles_deduplicate_one_physical_head(self):
        image = Image.new("RGB", (1000, 100), "black")
        tiles = list(pilot_tiles(image))
        self.assertEqual([w for w, _ in tiles], [(0, 0, 960, 100), (40, 0, 1000, 100)])
        self.assertEqual(tiles[0][1].getpixel((5, 105)), (255, 255, 255))
        a = native_detection(0.6, [100, 0, 120, 20], tiles[0][0])
        b = native_detection(0.8, [61, 0, 81, 20], tiles[1][0])
        c = native_detection(0.4, [120, 0, 124, 20], tiles[0][0])
        self.assertEqual(merge_detections([a, c, b]), [b, c])
        self.assertEqual(merge_detections([]), [])
