from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


MODEL_LABELS = {
    "vnet_baseline": "V-Net baseline",
    "transunet_r50": "TransUNet_R50",
    "transunet_se": "SE-TransUNet_R50",
    "transunet_eca": "ECA-TransUNet_R50",
    "transunet_attention_skip": "Attention Skip TransUNet_R50",
    "transunet_attention_skip_focal": "Attention Skip + Focal Loss TransUNet_R50",
}

DIR_MODEL_LABELS = {
    "official_synapse_cuda_full": "TransUNet_R50",
    "official_synapse_cuda_stage": "TransUNet_R50",
    "official_synapse_cuda_quick": "TransUNet_R50",
    "vnet_baseline_official_synapse_configured": "V-Net baseline",
    "transunet_r50_official_synapse_configured": "TransUNet_R50",
    "transunet_se_official_synapse_configured": "SE-TransUNet_R50",
    "transunet_eca_official_synapse_configured": "ECA-TransUNet_R50",
    "transunet_attention_skip_official_synapse_configured": "Attention Skip TransUNet_R50",
    "transunet_attention_skip_focal_official_synapse_configured": "Attention Skip + Focal Loss TransUNet_R50",
}


@dataclass(slots=True)
class TrainingArtifact:
    run_id: str
    model_name: str
    dataset_name: str
    status: str
    started_at: str = ""
    finished_at: str = ""
    epochs: int = 0
    iterations: int = 0
    max_iterations: int = 0
    latest_loss: str = ""
    checkpoint_count: int = 0
    latest_checkpoint: str = ""
    progress_path: str = ""
    log_path: str = ""
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def discover_training_artifacts(training_runs_root: str | Path) -> list[TrainingArtifact]:
    root = Path(training_runs_root)
    if not root.exists():
        return []
    artifacts: list[TrainingArtifact] = []
    for run_dir in sorted(root.iterdir(), key=lambda item: item.stat().st_mtime, reverse=True):
        if not run_dir.is_dir():
            continue
        progress_path = run_dir / "progress.jsonl"
        checkpoints = sorted(run_dir.glob("*.pth"), key=lambda item: item.stat().st_mtime)
        if not progress_path.exists() and not checkpoints:
            continue
        artifacts.append(_build_artifact(run_dir, progress_path, checkpoints))
    return artifacts


def _build_artifact(run_dir: Path, progress_path: Path, checkpoints: list[Path]) -> TrainingArtifact:
    events = _load_progress_events(progress_path)
    start_event = _first_event(events, "start")
    finish_event = _last_event(events, "finished")
    latest_iteration = _last_event(events, "iteration")
    latest_event = events[-1] if events else {}
    latest_checkpoint = checkpoints[-1] if checkpoints else _checkpoint_from_events(events)
    model_name = _model_name(run_dir.name, start_event)
    status = "training_completed_pending_eval" if finish_event else "training_artifact"
    if _has_eval_metrics(run_dir):
        status = "evaluated"
    return TrainingArtifact(
        run_id=run_dir.name,
        model_name=model_name,
        dataset_name=_dataset_name(run_dir.name),
        status=status,
        started_at=str(start_event.get("time", "")),
        finished_at=str(finish_event.get("time") or latest_event.get("time", "")),
        epochs=_to_int(latest_iteration.get("epoch") or finish_event.get("epoch")),
        iterations=_to_int(latest_iteration.get("iteration") or finish_event.get("iteration")),
        max_iterations=_to_int(latest_iteration.get("max_iterations") or finish_event.get("max_iterations")),
        latest_loss=_format_loss(latest_iteration.get("loss")),
        checkpoint_count=len(checkpoints),
        latest_checkpoint=str(latest_checkpoint) if latest_checkpoint else "",
        progress_path=str(progress_path) if progress_path.exists() else "",
        log_path=str(run_dir / "log.txt") if (run_dir / "log.txt").exists() else "",
        notes="训练完成，尚未归档验证指标" if status == "training_completed_pending_eval" else "",
    )


def _load_progress_events(progress_path: Path) -> list[dict[str, Any]]:
    if not progress_path.exists():
        return []
    events: list[dict[str, Any]] = []
    for line in progress_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            events.append(event)
    return events


def _first_event(events: list[dict[str, Any]], event_name: str) -> dict[str, Any]:
    return next((event for event in events if event.get("event") == event_name), {})


def _last_event(events: list[dict[str, Any]], event_name: str) -> dict[str, Any]:
    for event in reversed(events):
        if event.get("event") == event_name:
            return event
    return {}


def _checkpoint_from_events(events: list[dict[str, Any]]) -> Path | None:
    event = _last_event(events, "checkpoint")
    path = event.get("path")
    return Path(str(path)) if path else None


def _model_name(run_id: str, start_event: dict[str, Any]) -> str:
    event_model = str(start_event.get("model_variant") or start_event.get("model") or "")
    if event_model in MODEL_LABELS:
        return MODEL_LABELS[event_model]
    return DIR_MODEL_LABELS.get(run_id, run_id)


def _dataset_name(run_id: str) -> str:
    return "OfficialSynapse" if "official_synapse" in run_id else "Unknown"


def _has_eval_metrics(run_dir: Path) -> bool:
    return any(run_dir.glob("*metrics*.json")) or any(run_dir.glob("*metrics*.csv"))


def _to_int(value: object) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _format_loss(value: object) -> str:
    try:
        return f"{float(value):.6f}"
    except (TypeError, ValueError):
        return ""
