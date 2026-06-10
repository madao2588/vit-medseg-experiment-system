from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Iterable, Mapping


def render_markdown_report(
    title: str,
    summary: Mapping[str, object],
    metrics: Iterable[Mapping[str, object]],
) -> str:
    lines = [f"# {title}", ""]
    lines.append("## Summary")
    for key in sorted(summary):
        lines.append(f"- {key}: {summary[key]}")
    lines.extend(["", "## Metrics", "", "| case_id | dice | iou | hd95 |", "| --- | ---: | ---: | ---: |"])
    for row in metrics:
        lines.append(
            "| {case_id} | {dice} | {iou} | {hd95} |".format(
                case_id=row["case_id"],
                dice=_format_metric(row["dice"]),
                iou=_format_metric(row["iou"]),
                hd95=_format_metric(row["hd95"]),
            )
        )
    lines.append("")
    return "\n".join(lines)


def load_metrics_csv(path: str | Path) -> list[dict[str, object]]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        rows = []
        for row in csv.DictReader(handle):
            rows.append(
                {
                    "case_id": row["case_id"],
                    "dice": _parse_metric(row["dice"]),
                    "iou": _parse_metric(row["iou"]),
                    "hd95": _parse_metric(row["hd95"]),
                }
            )
        return rows


def write_markdown_report(content: str, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")


def _format_metric(value: object) -> str:
    number = float(value)
    if math.isinf(number):
        return "inf"
    return f"{number:.6f}"


def _parse_metric(value: str) -> float:
    return math.inf if value == "inf" else float(value)
