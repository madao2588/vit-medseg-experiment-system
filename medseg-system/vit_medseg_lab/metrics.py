from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Sequence

Mask = Sequence[Sequence[int]]


def load_text_mask(path: str | Path) -> list[list[int]]:
    rows: list[list[int]] = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        tokens = [token for token in re.split(r"[\s,]+", stripped) if token]
        try:
            rows.append([1 if int(token) > 0 else 0 for token in tokens])
        except ValueError as exc:
            raise ValueError(f"Invalid mask value at line {line_number} in {path}") from exc

    _validate_mask(rows)
    return rows


def dice_score(prediction: Mask, target: Mask) -> float:
    pred, truth = _flatten_pair(prediction, target)
    pred_sum = sum(pred)
    truth_sum = sum(truth)
    if pred_sum == 0 and truth_sum == 0:
        return 1.0
    intersection = sum(1 for pred_value, truth_value in zip(pred, truth) if pred_value and truth_value)
    return (2.0 * intersection) / (pred_sum + truth_sum)


def iou_score(prediction: Mask, target: Mask) -> float:
    pred, truth = _flatten_pair(prediction, target)
    union = sum(1 for pred_value, truth_value in zip(pred, truth) if pred_value or truth_value)
    if union == 0:
        return 1.0
    intersection = sum(1 for pred_value, truth_value in zip(pred, truth) if pred_value and truth_value)
    return intersection / union


def hd95(prediction: Mask, target: Mask) -> float:
    _validate_same_shape(prediction, target)
    if _binary_rows(prediction) == _binary_rows(target):
        return 0.0

    pred_boundary = _boundary_points(prediction)
    truth_boundary = _boundary_points(target)
    if not pred_boundary and not truth_boundary:
        return 0.0
    if not pred_boundary or not truth_boundary:
        return math.inf

    distances = _nearest_distances(pred_boundary, truth_boundary)
    distances.extend(_nearest_distances(truth_boundary, pred_boundary))
    return _percentile(distances, 95.0)


def _validate_mask(mask: Mask) -> None:
    if not mask:
        raise ValueError("Mask is empty")
    width = len(mask[0])
    if width == 0:
        raise ValueError("Mask row is empty")
    for row in mask:
        if len(row) != width:
            raise ValueError("Mask rows must have equal width")


def _validate_same_shape(prediction: Mask, target: Mask) -> None:
    _validate_mask(prediction)
    _validate_mask(target)
    if len(prediction) != len(target) or len(prediction[0]) != len(target[0]):
        raise ValueError("Prediction and target masks must have the same shape")


def _binary_rows(mask: Mask) -> list[list[int]]:
    return [[1 if value > 0 else 0 for value in row] for row in mask]


def _flatten_pair(prediction: Mask, target: Mask) -> tuple[list[int], list[int]]:
    _validate_same_shape(prediction, target)
    pred = [1 if value > 0 else 0 for row in prediction for value in row]
    truth = [1 if value > 0 else 0 for row in target for value in row]
    return pred, truth


def _boundary_points(mask: Mask) -> list[tuple[int, int]]:
    binary = _binary_rows(mask)
    height = len(binary)
    width = len(binary[0])
    points: list[tuple[int, int]] = []
    for row_index, row in enumerate(binary):
        for column_index, value in enumerate(row):
            if not value:
                continue
            neighbors = (
                (row_index - 1, column_index),
                (row_index + 1, column_index),
                (row_index, column_index - 1),
                (row_index, column_index + 1),
            )
            if any(
                neighbor_row < 0
                or neighbor_row >= height
                or neighbor_col < 0
                or neighbor_col >= width
                or binary[neighbor_row][neighbor_col] == 0
                for neighbor_row, neighbor_col in neighbors
            ):
                points.append((row_index, column_index))
    return points


def _nearest_distances(
    source: Sequence[tuple[int, int]],
    target: Sequence[tuple[int, int]],
) -> list[float]:
    distances: list[float] = []
    for source_row, source_col in source:
        nearest = min(
            math.hypot(source_row - target_row, source_col - target_col)
            for target_row, target_col in target
        )
        distances.append(nearest)
    return distances


def _percentile(values: Sequence[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * percentile / 100.0
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return ordered[int(rank)]
    fraction = rank - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction
