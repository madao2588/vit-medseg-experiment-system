from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class ExperimentRun:
    run_id: str
    project_name: str
    model_name: str
    dataset_name: str
    status: str = "created"
    metrics_path: str = ""
    report_path: str = ""
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExperimentRun":
        return cls(**data)


def append_run(path: str | Path, run: ExperimentRun) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(run.to_dict(), ensure_ascii=False) + "\n")


def load_runs(path: str | Path) -> list[ExperimentRun]:
    source = Path(path)
    if not source.exists():
        return []
    runs: list[ExperimentRun] = []
    for line_number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            runs.append(ExperimentRun.from_dict(json.loads(line)))
        except (TypeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid log record at line {line_number} in {source}") from exc
    return runs


def summarize_runs(runs: list[ExperimentRun]) -> dict[str, int]:
    summary: dict[str, int] = {"total": len(runs)}
    for run in runs:
        summary[run.status] = summary.get(run.status, 0) + 1
    return summary
