import tempfile
import unittest
from pathlib import Path

from vit_medseg_lab.dataset import build_manifest, split_cases


class DatasetTests(unittest.TestCase):
    def test_build_manifest_pairs_images_and_masks_by_case_id(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            images = root / "images"
            masks = root / "masks"
            images.mkdir()
            masks.mkdir()
            (images / "case_001.png").write_text("image", encoding="utf-8")
            (images / "case_002.nii.gz").write_text("image", encoding="utf-8")
            (masks / "case_001.png").write_text("mask", encoding="utf-8")
            (masks / "case_002.nii.gz").write_text("mask", encoding="utf-8")

            manifest = build_manifest(images, masks)

            self.assertEqual([record.case_id for record in manifest], ["case_001", "case_002"])
            self.assertEqual(manifest[1].image_path.name, "case_002.nii.gz")
            self.assertEqual(manifest[1].mask_path.name, "case_002.nii.gz")

    def test_split_cases_is_deterministic_and_keeps_case_ids_disjoint(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            images = root / "images"
            masks = root / "masks"
            images.mkdir()
            masks.mkdir()
            for index in range(10):
                name = f"case_{index:03d}.txt"
                (images / name).write_text("image", encoding="utf-8")
                (masks / name).write_text("mask", encoding="utf-8")

            manifest = build_manifest(images, masks)
            split_a = split_cases(manifest, train_ratio=0.7, seed=2026)
            split_b = split_cases(manifest, train_ratio=0.7, seed=2026)

            self.assertEqual(split_a, split_b)
            self.assertEqual(len(split_a["train"]), 7)
            self.assertEqual(len(split_a["val"]), 3)
            self.assertTrue(set(split_a["train"]).isdisjoint(split_a["val"]))


if __name__ == "__main__":
    unittest.main()
