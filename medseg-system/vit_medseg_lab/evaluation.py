from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Iterable

from .dataset import case_id_from_path
from .metrics import dice_score, hd95, iou_score, load_text_mask


def evaluate_predictions(prediction_dir: str | Path, mask_dir: str | Path) -> list[dict[str, float | str]]:
    predictions = _file_map(prediction_dir)
    masks = _file_map(mask_dir)
    missing_masks = sorted(set(predictions) - set(masks))
    missing_predictions = sorted(set(masks) - set(predictions))
    if missing_masks or missing_predictions:
        details = []
        if missing_masks:
            details.append(f"missing masks: {', '.join(missing_masks[:10])}")
        if missing_predictions:
            details.append(f"missing predictions: {', '.join(missing_predictions[:10])}")
        raise ValueError("; ".join(details))

    rows: list[dict[str, float | str]] = []
    for case_id in sorted(predictions):
        prediction = load_text_mask(predictions[case_id])
        target = load_text_mask(masks[case_id])
        rows.append(
            {
                "case_id": case_id,
                "dice": dice_score(prediction, target),
                "iou": iou_score(prediction, target),
                "hd95": hd95(prediction, target),
            }
        )

    if rows:
        rows.append(
            {
                "case_id": "mean",
                "dice": _mean(row["dice"] for row in rows),
                "iou": _mean(row["iou"] for row in rows),
                "hd95": _mean(row["hd95"] for row in rows),
            }
        )
    return rows


def write_metrics_csv(rows: Iterable[dict[str, float | str]], path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["case_id", "dice", "iou", "hd95"]
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _format_value(row[key]) for key in fieldnames})


def _file_map(directory: str | Path) -> dict[str, Path]:
    root = Path(directory)
    if not root.exists():
        raise FileNotFoundError(f"Directory does not exist: {root}")
    return {
        case_id_from_path(path): path
        for path in sorted(item for item in root.iterdir() if item.is_file())
    }


def _mean(values: Iterable[float | str]) -> float:
    numeric_values = [float(value) for value in values]
    if not numeric_values:
        return 0.0
    if any(math.isinf(value) for value in numeric_values):
        return math.inf
    return sum(numeric_values) / len(numeric_values)


def _format_value(value: float | str) -> str:
    if isinstance(value, str):
        return value
    if math.isinf(value):
        return "inf"
    return f"{value:.6f}"
