from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .dashboard import build_dashboard_from_files, write_dashboard
from .experiment_log import ExperimentRun


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT_ROOT = WORKSPACE_ROOT / "outputs" / "vit-transunet-experiment-rebuild"
SYSTEM_WORK = PACKAGE_ROOT / "work"
TRANSUNET_DATA = WORKSPACE_ROOT / "work" / "datasets" / "TransUNetDrive" / "prepared"
TRANSUNET_LISTS = TRANSUNET_DATA / "lists"
EVALUATION_ROOT = WORKSPACE_ROOT / "work" / "evaluation_runs"
TRAINING_ROOT = WORKSPACE_ROOT / "work" / "training_runs"
VENV_PYTHON = WORKSPACE_ROOT / "work" / "venvs" / "transunet" / "Scripts" / "python.exe"
PROJECT_NAME = "医学图像分割实验管理与评估软件"

MODEL_LABELS = {
    "vnet_baseline": "V-Net baseline",
    "transunet_r50": "TransUNet_R50",
    "transunet_se": "SE-TransUNet_R50",
    "transunet_eca": "ECA-TransUNet_R50",
    "transunet_attention_skip": "Attention Skip TransUNet_R50",
    "transunet_attention_skip_focal": "Attention Skip + Focal Loss TransUNet_R50",
}
TRAINING_DIRS = {
    "vnet_baseline": TRAINING_ROOT / "vnet_baseline_official_synapse_configured",
    "transunet_r50": TRAINING_ROOT / "transunet_r50_official_synapse_configured",
    "transunet_se": TRAINING_ROOT / "transunet_se_official_synapse_configured",
    "transunet_eca": TRAINING_ROOT / "transunet_eca_official_synapse_configured",
    "transunet_attention_skip": TRAINING_ROOT / "transunet_attention_skip_official_synapse_configured",
    "transunet_attention_skip_focal": TRAINING_ROOT
    / "transunet_attention_skip_focal_official_synapse_configured",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a configured local model and archive dashboard outputs.")
    parser.add_argument("--model", choices=tuple(MODEL_LABELS), required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--max-epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--base-lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    snapshot_path = TRAINING_DIRS[args.model]
    eval_dir = EVALUATION_ROOT / snapshot_path.name
    metrics_output = _metrics_output_path(args.model, eval_dir)
    command = _evaluation_command(args, snapshot_path, metrics_output)

    print("model:", args.model)
    print("model_label:", MODEL_LABELS[args.model])
    print("snapshot_path:", snapshot_path)
    print("metrics_output:", metrics_output)
    print("device:", args.device)
    print("command:", " ".join(command))
    if args.dry_run:
        print("Dry run complete. Evaluation command is valid; real evaluation was not started.")
        return 0

    eval_dir.mkdir(parents=True, exist_ok=True)
    completed = subprocess.run(command, cwd=EXPERIMENT_ROOT)
    if completed.returncode != 0:
        return completed.returncode

    archive_evaluation_outputs()
    print("Archived metrics and regenerated dashboard:", SYSTEM_WORK / "dashboard.html")
    return 0


def _python() -> str:
    return str(VENV_PYTHON if VENV_PYTHON.exists() else Path(sys.executable))


def _metrics_output_path(model: str, eval_dir: Path) -> Path:
    if model == "vnet_baseline":
        return eval_dir / "vnet_validation_metrics.json"
    return eval_dir / f"{model}_validation_metrics.json"


def _evaluation_command(args: argparse.Namespace, snapshot_path: Path, metrics_output: Path) -> list[str]:
    if args.model == "vnet_baseline":
        return [
            _python(),
            str(EXPERIMENT_ROOT / "scripts" / "evaluate_vnet_baseline.py"),
            "--volume-path",
            str(TRANSUNET_DATA),
            "--list-dir",
            str(TRANSUNET_LISTS),
            "--snapshot-path",
            str(snapshot_path),
            "--num-classes",
            "9",
            "--device",
            args.device,
            "--metrics-output",
            str(metrics_output),
        ]
    return [
        _python(),
        "test.py",
        "--dataset",
        "OfficialSynapse",
        "--volume_path",
        str(TRANSUNET_DATA),
        "--list_dir",
        str(TRANSUNET_LISTS),
        "--num_classes",
        "9",
        "--device",
        args.device,
        "--max_epochs",
        str(args.max_epochs),
        "--batch_size",
        str(args.batch_size),
        "--base_lr",
        str(args.base_lr),
        "--seed",
        str(args.seed),
        "--snapshot_path",
        str(snapshot_path),
        "--model_variant",
        args.model,
        "--metrics_output",
        str(metrics_output),
    ]


def archive_evaluation_outputs() -> None:
    records = _discover_metric_records()
    if not records:
        raise FileNotFoundError(f"No evaluation metric JSON files found under {EVALUATION_ROOT}")
    SYSTEM_WORK.mkdir(parents=True, exist_ok=True)
    _write_comparison(records)
    _write_batch_summary(records)
    _write_runs(records)
    _write_report(records)
    _write_project_summary(records)
    _write_dashboard()


def _discover_metric_records() -> list[dict[str, Any]]:
    latest_by_model: dict[str, dict[str, Any]] = {}
    for path in sorted(EVALUATION_ROOT.glob("**/*.json"), key=lambda item: item.stat().st_mtime):
        try:
            metrics = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if not all(key in metrics for key in ("model", "mean_dice", "mean_iou", "mean_hd95")):
            continue
        model = str(metrics["model"])
        record = {
            "model": model,
            "label": str(metrics.get("model_label") or MODEL_LABELS.get(model, model)),
            "metrics": metrics,
            "path": path,
            "metrics_path": _display_path(path),
            "dice": float(metrics["mean_dice"]),
            "iou": float(metrics["mean_iou"]),
            "hd95": float(metrics["mean_hd95"]),
            "checkpoint": str(metrics.get("checkpoint", "")),
            "updated_at": path.stat().st_mtime,
        }
        latest_by_model[model] = record
    return sorted(latest_by_model.values(), key=lambda row: (-row["dice"], row["hd95"], row["model"]))


def _display_path(path: Path) -> str:
    return os.path.relpath(path, PACKAGE_ROOT)


def _write_comparison(records: list[dict[str, Any]]) -> None:
    with (SYSTEM_WORK / "comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["rank", "model", "dice", "iou", "hd95", "metrics_path"])
        writer.writeheader()
        for rank, record in enumerate(records, start=1):
            writer.writerow(_comparison_row(rank, record))


def _write_batch_summary(records: list[dict[str, Any]]) -> None:
    with (SYSTEM_WORK / "batch_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["model", "dice", "iou", "hd95", "metrics_path"])
        writer.writeheader()
        for record in records:
            row = _comparison_row(0, record)
            row.pop("rank")
            writer.writerow(row)


def _comparison_row(rank: int, record: dict[str, Any]) -> dict[str, str | int]:
    return {
        "rank": rank,
        "model": record["model"],
        "dice": f"{record['dice']:.6f}",
        "iou": f"{record['iou']:.6f}",
        "hd95": f"{record['hd95']:.6f}",
        "metrics_path": record["metrics_path"],
    }


def _write_runs(records: list[dict[str, Any]]) -> None:
    existing_created_at: dict[str, str] = {}
    runs_path = SYSTEM_WORK / "runs.jsonl"
    if runs_path.exists():
        for line in runs_path.read_text(encoding="utf-8").splitlines():
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            existing_created_at[str(payload.get("run_id", ""))] = str(payload.get("created_at", ""))

    with runs_path.open("w", encoding="utf-8") as handle:
        for record in records:
            run_id = _run_id(record)
            run = ExperimentRun(
                run_id=run_id,
                project_name=PROJECT_NAME,
                model_name=record["model"],
                dataset_name=str(record["metrics"].get("dataset", "OfficialSynapse")),
                status="completed",
                metrics_path=record["metrics_path"],
                report_path="work\\report.md",
                created_at=existing_created_at.get(run_id) or datetime.now(timezone.utc).isoformat(),
                notes=f"CUDA/CPU validation on {record['metrics'].get('case_count', 0)} OfficialSynapse volumes.",
            )
            handle.write(json.dumps(run.to_dict(), ensure_ascii=False, separators=(",", ":")) + "\n")


def _run_id(record: dict[str, Any]) -> str:
    checkpoint = Path(str(record["checkpoint"])).stem or "checkpoint"
    compact_checkpoint = re.sub(r"[^a-zA-Z0-9]+", "-", checkpoint).strip("-").lower()
    model = re.sub(r"[^a-zA-Z0-9]+", "-", str(record["model"])).strip("-").lower()
    return f"official-synapse-{model}-eval-{compact_checkpoint}"


def _write_report(records: list[dict[str, Any]]) -> None:
    lines = [
        "# 医学图像分割真实验证报告",
        "",
        "## Summary",
        "- dataset: OfficialSynapse",
        f"- validation cases: {records[0]['metrics'].get('case_count', 0)}",
        "- evaluation scope: full validation volumes from `test_vol.txt`",
        "- compared models: " + ", ".join(record["label"] for record in records),
        "",
        "## Model Ranking",
        "",
        "| rank | model | dice | iou | hd95 | checkpoint |",
        "| ---: | --- | ---: | ---: | ---: | --- |",
    ]
    for rank, record in enumerate(records, start=1):
        lines.append(
            f"| {rank} | {record['model']} | {record['dice']:.6f} | {record['iou']:.6f} | "
            f"{record['hd95']:.6f} | {record['checkpoint']} |"
        )
    for record in records:
        metrics = record["metrics"]
        lines.extend(
            [
                "",
                f"## {record['label']} ({record['model']})",
                "",
                f"- checkpoint: {metrics.get('checkpoint', '')}",
                f"- validation cases: {metrics.get('case_count', 0)}",
                f"- mean dice: {record['dice']:.6f}",
                f"- mean iou: {record['iou']:.6f}",
                f"- mean hd95: {record['hd95']:.6f}",
                "",
                "### Case Metrics",
                "",
                "| case_id | dice | iou | hd95 |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for case in metrics.get("cases", []):
            lines.append(
                f"| {case['case']} | {case['mean_dice']:.6f} | {case['mean_iou']:.6f} | {case['mean_hd95']:.6f} |"
            )
        lines.extend(["", "### Class Metrics", "", "| class | dice | iou | hd95 |", "| --- | ---: | ---: | ---: |"])
        for cls in metrics.get("classes", []):
            lines.append(f"| class {cls['class']} | {cls['dice']:.6f} | {cls['iou']:.6f} | {cls['hd95']:.6f} |")
    (SYSTEM_WORK / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_project_summary(records: list[dict[str, Any]]) -> None:
    summary = {
        "project_name": PROJECT_NAME,
        "run_summary": {"total": len(records), "completed": len(records)},
        "comparison": [
            {
                "model": record["model"],
                "metrics_path": record["metrics_path"],
                "dice": record["dice"],
                "iou": record["iou"],
                "hd95": record["hd95"],
            }
            for record in records
        ],
        "operation_entry": "POST /api/run with eval_configured_* jobs from local execution page",
        "dashboard": "work\\dashboard.html",
        "verification": {
            "dataset": "OfficialSynapse",
            "case_count": records[0]["metrics"].get("case_count", 0),
            "models_evaluated": [record["model"] for record in records],
            "metrics_outputs": [record["metrics_path"] for record in records],
            "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        },
    }
    (SYSTEM_WORK / "project_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_dashboard() -> None:
    content = build_dashboard_from_files(
        title="医学图像分割实验管理与评估软件 V1.0",
        comparison_path=SYSTEM_WORK / "comparison.csv",
        batch_summary_path=SYSTEM_WORK / "batch_summary.csv",
        runs_path=SYSTEM_WORK / "runs.jsonl",
        validation_path=SYSTEM_WORK / "validation.txt",
        report_path=SYSTEM_WORK / "report.md",
        summary_path=SYSTEM_WORK / "project_summary.json",
    )
    write_dashboard(content, SYSTEM_WORK / "dashboard.html")


if __name__ == "__main__":
    raise SystemExit(main())
