from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .dataset import case_id_from_path
from .metrics import load_text_mask


@dataclass(frozen=True, slots=True)
class ValidationIssue:
    level: str
    code: str
    message: str


def validate_case_directories(prediction_dir: str | Path, mask_dir: str | Path) -> list[ValidationIssue]:
    predictions = _file_map(prediction_dir)
    masks = _file_map(mask_dir)
    issues: list[ValidationIssue] = []

    for case_id in sorted(set(predictions) - set(masks)):
        issues.append(ValidationIssue("error", "missing_mask", f"Mask is missing for {case_id}"))
    for case_id in sorted(set(masks) - set(predictions)):
        issues.append(ValidationIssue("error", "missing_prediction", f"Prediction is missing for {case_id}"))

    for case_id in sorted(set(predictions) & set(masks)):
        try:
            pred_mask = load_text_mask(predictions[case_id])
            truth_mask = load_text_mask(masks[case_id])
        except ValueError as exc:
            issues.append(ValidationIssue("error", "invalid_mask", f"{case_id}: {exc}"))
            continue

        pred_shape = (len(pred_mask), len(pred_mask[0]))
        truth_shape = (len(truth_mask), len(truth_mask[0]))
        if pred_shape != truth_shape:
            issues.append(
                ValidationIssue(
                    "error",
                    "shape_mismatch",
                    f"{case_id}: prediction shape {pred_shape} differs from mask shape {truth_shape}",
                )
            )

    return issues


def issues_to_text(issues: list[ValidationIssue]) -> str:
    if not issues:
        return "Validation passed: no issues found.\n"
    lines = ["level,code,message"]
    for issue in issues:
        lines.append(f"{issue.level},{issue.code},{issue.message}")
    return "\n".join(lines) + "\n"


def has_errors(issues: list[ValidationIssue]) -> bool:
    return any(issue.level == "error" for issue in issues)


def _file_map(directory: str | Path) -> dict[str, Path]:
    root = Path(directory)
    if not root.exists():
        raise FileNotFoundError(f"Directory does not exist: {root}")
    return {
        case_id_from_path(path): path
        for path in sorted(item for item in root.iterdir() if item.is_file())
    }
