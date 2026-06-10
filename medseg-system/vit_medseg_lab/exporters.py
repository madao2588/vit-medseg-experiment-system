from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .experiment_log import ExperimentRun, summarize_runs


def write_json_summary(payload: dict[str, Any], path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def build_project_summary(
    project_name: str,
    runs: list[ExperimentRun],
    comparison: list[dict[str, str | float]] | None = None,
) -> dict[str, Any]:
    return {
        "project_name": project_name,
        "run_summary": summarize_runs(runs),
        "comparison": comparison or [],
    }
