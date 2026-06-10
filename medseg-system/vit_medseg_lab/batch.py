from __future__ import annotations

import csv
from pathlib import Path

from .evaluation import evaluate_predictions, write_metrics_csv


def batch_evaluate(
    predictions_root: str | Path,
    mask_dir: str | Path,
    output_dir: str | Path,
) -> list[dict[str, str | float]]:
    root = Path(predictions_root)
    if not root.exists():
        raise FileNotFoundError(f"Predictions root does not exist: {root}")
    target_root = Path(output_dir)
    target_root.mkdir(parents=True, exist_ok=True)

    summaries: list[dict[str, str | float]] = []
    for model_dir in sorted(item for item in root.iterdir() if item.is_dir()):
        metrics = evaluate_predictions(model_dir, mask_dir)
        metrics_path = target_root / f"{model_dir.name}_metrics.csv"
        write_metrics_csv(metrics, metrics_path)
        mean_row = next((row for row in metrics if row["case_id"] == "mean"), None)
        if mean_row is None:
            continue
        summaries.append(
            {
                "model": model_dir.name,
                "metrics_path": str(metrics_path),
                "dice": float(mean_row["dice"]),
                "iou": float(mean_row["iou"]),
                "hd95": float(mean_row["hd95"]),
            }
        )

    return summaries


def write_batch_summary(rows: list[dict[str, str | float]], path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["model", "dice", "iou", "hd95", "metrics_path"])
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "model": row["model"],
                    "dice": f"{float(row['dice']):.6f}",
                    "iou": f"{float(row['iou']):.6f}",
                    "hd95": f"{float(row['hd95']):.6f}",
                    "metrics_path": row["metrics_path"],
                }
            )
