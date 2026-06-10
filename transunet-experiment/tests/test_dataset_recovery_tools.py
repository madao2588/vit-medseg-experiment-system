import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class DatasetRecoveryToolTests(unittest.TestCase):
    def test_demo_dataset_can_be_generated_and_inspected_without_torch(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir) / "data" / "MyDataset"

            create_result = subprocess.run(
                [
                    sys.executable,
                    "scripts/create_demo_dataset.py",
                    "--root",
                    str(root),
                    "--train-cases",
                    "2",
                    "--val-cases",
                    "1",
                    "--slices-per-case",
                    "2",
                    "--image-size",
                    "16",
                    "--seed",
                    "2026",
                ],
                cwd=ROOT,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True,
            )

            self.assertIn("Demo dataset written", create_result.stdout)
            self.assertTrue((root / "case001_slice001.npz").exists())
            self.assertTrue((root / "case002_slice002.npz").exists())
            self.assertTrue((root / "lists" / "train.txt").exists())
            self.assertTrue((root / "lists" / "test_vol.txt").exists())

            inspect_result = subprocess.run(
                [
                    sys.executable,
                    "scripts/inspect_dataset.py",
                    "--root",
                    str(root),
                    "--list-dir",
                    str(root / "lists"),
                    "--json",
                ],
                cwd=ROOT,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True,
            )
            report = json.loads(inspect_result.stdout)

            self.assertEqual(report["train_entries"], 4)
            self.assertEqual(report["test_vol_entries"], 1)
            self.assertEqual(report["missing_train_npz"], [])
            self.assertEqual(report["invalid_train_npz"], [])
            self.assertIn(report["status"], ["ok", "warning"])

            if report["h5py_available"]:
                self.assertEqual(report["missing_test_h5"], [])
            else:
                self.assertEqual(report["fallback_test_npz"], ["case003"])

    def test_recovered_test_entry_supports_dry_run_without_torch(self):
        result = subprocess.run(
            [sys.executable, "test.py", "--dry_run", "--dataset", "MyDataset"],
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )

        self.assertIn("Dry run complete", result.stdout)
        self.assertIn("volume_path", result.stdout)
        self.assertIn("snapshot_path", result.stdout)

    def test_nifti_prepare_script_can_plan_pairs_and_split_without_medical_deps(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            image_dir = tmp / "averaged-training-images"
            label_dir = tmp / "averaged-training-labels"
            output_dir = tmp / "prepared"
            image_dir.mkdir()
            label_dir.mkdir()
            for name in ["case001.nii.gz", "case002.nii.gz", "case003.nii.gz"]:
                (image_dir / name).write_text("placeholder", encoding="utf-8")
                (label_dir / name).write_text("placeholder", encoding="utf-8")

            result = subprocess.run(
                [
                    sys.executable,
                    "scripts/prepare_dataset_from_nifti.py",
                    "--image-dir",
                    str(image_dir),
                    "--label-dir",
                    str(label_dir),
                    "--out-root",
                    str(output_dir),
                    "--train-cases",
                    "2",
                    "--seed",
                    "2026",
                    "--dry-run",
                    "--json",
                ],
                cwd=ROOT,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True,
            )
            report = json.loads(result.stdout)

            self.assertEqual(report["status"], "planned")
            self.assertEqual(report["paired_cases"], 3)
            self.assertEqual(report["train_cases"], 2)
            self.assertEqual(report["validation_cases"], 1)
            self.assertEqual(report["missing_labels"], [])
            self.assertFalse((output_dir / "lists" / "train.txt").exists())

    def test_nifti_prepare_script_pairs_synapse_avg_and_seg_names(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            image_dir = tmp / "averaged-training-images"
            label_dir = tmp / "averaged-training-labels"
            output_dir = tmp / "prepared"
            image_dir.mkdir()
            label_dir.mkdir()
            for case_id in ["DET0000101", "DET0000201", "DET0000801"]:
                (image_dir / f"{case_id}_avg.nii.gz").write_text("placeholder", encoding="utf-8")
                (label_dir / f"{case_id}_avg_seg.nii.gz").write_text("placeholder", encoding="utf-8")

            result = subprocess.run(
                [
                    sys.executable,
                    "scripts/prepare_dataset_from_nifti.py",
                    "--image-dir",
                    str(image_dir),
                    "--label-dir",
                    str(label_dir),
                    "--out-root",
                    str(output_dir),
                    "--train-cases",
                    "2",
                    "--seed",
                    "2026",
                    "--dry-run",
                    "--json",
                ],
                cwd=ROOT,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True,
            )
            report = json.loads(result.stdout)

            self.assertEqual(report["paired_cases"], 3)
            self.assertEqual(report["missing_labels"], [])
            self.assertTrue(all(case_id.endswith("_avg") for case_id in report["train_case_ids"]))

    def test_nifti_prepare_script_uses_explicit_validation_cases_and_skips_appledouble_files(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            image_dir = tmp / "imagesTr"
            label_dir = tmp / "labelsTr"
            output_dir = tmp / "prepared"
            image_dir.mkdir()
            label_dir.mkdir()
            case_ids = [
                "la_003",
                "la_004",
                "la_005",
                "la_007",
                "la_009",
                "la_010",
                "la_011",
                "la_014",
                "la_016",
                "la_017",
                "la_018",
                "la_019",
                "la_020",
                "la_021",
                "la_022",
                "la_023",
                "la_024",
                "la_026",
                "la_029",
                "la_030",
            ]
            for case_id in case_ids:
                (image_dir / f"{case_id}.nii.gz").write_text("placeholder", encoding="utf-8")
                (label_dir / f"{case_id}.nii.gz").write_text("placeholder", encoding="utf-8")
            (image_dir / "._la_029.nii.gz").write_text("appledouble", encoding="utf-8")
            (label_dir / "._la_029.nii.gz").write_text("appledouble", encoding="utf-8")

            result = subprocess.run(
                [
                    sys.executable,
                    "scripts/prepare_dataset_from_nifti.py",
                    "--image-dir",
                    str(image_dir),
                    "--label-dir",
                    str(label_dir),
                    "--out-root",
                    str(output_dir),
                    "--train-cases",
                    "16",
                    "--validation-case-ids",
                    "la_016",
                    "la_024",
                    "la_010",
                    "la_026",
                    "--dry-run",
                    "--json",
                ],
                cwd=ROOT,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True,
            )
            report = json.loads(result.stdout)

            self.assertEqual(report["paired_cases"], 20)
            self.assertEqual(report["train_cases"], 16)
            self.assertEqual(report["validation_cases"], 4)
            self.assertEqual(report["validation_case_ids"], ["la_010", "la_016", "la_024", "la_026"])


if __name__ == "__main__":
    unittest.main()
