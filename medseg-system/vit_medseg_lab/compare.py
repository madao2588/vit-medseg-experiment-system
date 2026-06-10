from __future__ import annotations

import csv
from pathlib import Path

from .reports import load_metrics_csv


def compare_metric_files(metric_files: list[str | Path], sort_by: str = "dice") -> list[dict[str, str | float]]:
    if sort_by not in {"dice", "iou", "hd95"}:
        raise ValueError("sort_by must be one of: dice, iou, hd95")

    rows: list[dict[str, str | float]] = []
    for metric_file in metric_files:
        path = Path(metric_file)
        metrics = load_metrics_csv(path)
        mean_row = next((row for row in metrics if row["case_id"] == "mean"), None)
        if mean_row is None:
            raise ValueError(f"Metrics file has no mean row: {path}")
        rows.append(
            {
                "model": path.stem.replace("_metrics", ""),
                "metrics_path": str(path),
                "dice": float(mean_row["dice"]),
                "iou": float(mean_row["iou"]),
                "hd95": float(mean_row["hd95"]),
            }
        )

    reverse = sort_by in {"dice", "iou"}
    rows.sort(key=lambda row: float(row[sort_by]), reverse=reverse)
    return rows


def write_comparison_csv(rows: list[dict[str, str | float]], path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["rank", "model", "dice", "iou", "hd95", "metrics_path"])
        writer.writeheader()
        for index, row in enumerate(rows, start=1):
            writer.writerow(
                {
                    "rank": index,
                    "model": row["model"],
                    "dice": f"{float(row['dice']):.6f}",
                    "iou": f"{float(row['iou']):.6f}",
                    "hd95": f"{float(row['hd95']):.6f}",
                    "metrics_path": row["metrics_path"],
                }
            )
