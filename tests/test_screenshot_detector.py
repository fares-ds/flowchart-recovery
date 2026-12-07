import sys
import unittest
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "notebooks"))
from screenshot_detector import _merge, _native_box, _truncated, _whole_or_tiles


class ScreenshotDetectorTests(unittest.TestCase):
    def test_full_page_box_is_reprojected_and_tiles_skip_padding(self):
        views = list(_whole_or_tiles(Image.new("RGB", (1920, 960))))
        scaled, region, full = views[0]
        self.assertTrue(full)
        self.assertEqual(_native_box((20, 10, 40, 30), scaled.size, region), [40, 20, 80, 60])
        image = Image.new("RGB", (55, 20))
        (native, region, full), = _whole_or_tiles(image)
        self.assertFalse(full)
        self.assertIsNone(_native_box((60, 0, 90, 20), native.size, region))
        self.assertEqual(_native_box((50, 10, 90, 29), native.size, region), [50, 10, 55, 20])

    def test_suppress_cropped_seams_but_keep_image_edges(self):
        self.assertTrue(_truncated([959, 0, 1100, 30], (958, 0, 1918, 500), (2000, 500)))
        self.assertFalse(_truncated([0, 0, 50, 30], (0, 0, 960, 500), (2000, 500)))

    def test_merge_across_classes_and_use_stable_reading_order(self):
        taken = _merge([(.55, [30, 10, 70, 30], "process"),
                        (.75, [31, 10, 69, 30], "data"), (.40, [2, 1, 7, 5], "decision")],
                       [(.35, [20, 1, 30, 8]), (.70, [21, 1, 30, 8])])
        self.assertEqual([(n["id"], n["kind"]) for n in taken["nodes"]],
                         [("n1", "decision"), ("n2", "data")])
        self.assertEqual(taken["heads"], [[21, 1, 30, 8]])


if __name__ == "__main__":
    unittest.main()
