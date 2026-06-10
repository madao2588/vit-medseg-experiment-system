import tempfile
import unittest
from math import isclose
from pathlib import Path

from vit_medseg_lab.metrics import dice_score, hd95, iou_score, load_text_mask


class MetricsTests(unittest.TestCase):
    def test_load_text_mask_reads_space_and_comma_separated_values(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            mask_file = Path(temp_dir) / "mask.txt"
            mask_file.write_text("1 0 1\n0,1,0\n", encoding="utf-8")

            self.assertEqual(load_text_mask(mask_file), [[1, 0, 1], [0, 1, 0]])

    def test_overlap_metrics_handle_identical_and_partial_masks(self):
        truth = [[1, 1, 0], [0, 1, 0]]
        pred = [[1, 0, 0], [0, 1, 1]]

        self.assertEqual(dice_score(truth, truth), 1.0)
        self.assertEqual(iou_score(truth, truth), 1.0)
        self.assertTrue(isclose(dice_score(pred, truth), 4 / 6))
        self.assertTrue(isclose(iou_score(pred, truth), 2 / 4))

    def test_hd95_is_zero_for_identical_masks_and_positive_for_shifted_masks(self):
        truth = [[0, 0, 0, 0], [0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]]
        shifted = [[0, 0, 0, 0], [0, 0, 1, 1], [0, 0, 1, 1], [0, 0, 0, 0]]

        self.assertEqual(hd95(truth, truth), 0.0)
        self.assertGreater(hd95(shifted, truth), 0.0)


if __name__ == "__main__":
    unittest.main()
