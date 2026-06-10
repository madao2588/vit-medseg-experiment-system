import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from vit_medseg_lab.config import ExperimentConfig
from vit_medseg_lab.reports import render_markdown_report


class ReportsAndCliTests(unittest.TestCase):
    def test_experiment_config_round_trips_to_json(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "config.json"
            config = ExperimentConfig(project_name="MedSeg Demo", version="V1.0", seed=2026)

            config.to_json(path)
            loaded = ExperimentConfig.from_json(path)

            self.assertEqual(loaded.project_name, "MedSeg Demo")
            self.assertEqual(loaded.version, "V1.0")
            self.assertEqual(loaded.seed, 2026)

    def test_render_markdown_report_includes_metrics_table(self):
        report = render_markdown_report(
            title="Demo Report",
            summary={"model": "ECA-TransUNet_R50", "dataset": "Demo"},
            metrics=[
                {"case_id": "case_001", "dice": 0.9, "iou": 0.82, "hd95": 1.5},
                {"case_id": "mean", "dice": 0.9, "iou": 0.82, "hd95": 1.5},
            ],
        )

        self.assertIn("# Demo Report", report)
        self.assertIn("| case_001 | 0.900000 | 0.820000 | 1.500000 |", report)
        self.assertIn("ECA-TransUNet_R50", report)

    def test_cli_init_and_evaluate_generate_expected_files(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir) / "project"
            project_root.mkdir()
            config_path = project_root / "config.json"

            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "vit_medseg_lab.cli",
                    "init",
                    "--output",
                    str(config_path),
                    "--project-name",
                    "CLI Demo",
                ],
                check=True,
            )
            config_data = json.loads(config_path.read_text(encoding="utf-8"))
            self.assertEqual(config_data["project_name"], "CLI Demo")

            pred_dir = project_root / "pred"
            mask_dir = project_root / "mask"
            pred_dir.mkdir()
            mask_dir.mkdir()
            (pred_dir / "case_001.txt").write_text("1 0\n0 1\n", encoding="utf-8")
            (mask_dir / "case_001.txt").write_text("1 1\n0 1\n", encoding="utf-8")
            metrics_path = project_root / "metrics.csv"

            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "vit_medseg_lab.cli",
                    "evaluate",
                    "--predictions",
                    str(pred_dir),
                    "--masks",
                    str(mask_dir),
                    "--output",
                    str(metrics_path),
                ],
                check=True,
            )

            with metrics_path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))

            self.assertEqual(rows[0]["case_id"], "case_001")
            self.assertEqual(rows[-1]["case_id"], "mean")


if __name__ == "__main__":
    unittest.main()
