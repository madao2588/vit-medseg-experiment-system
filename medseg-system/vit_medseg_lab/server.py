from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT_ROOT = WORKSPACE_ROOT / "outputs" / "vit-transunet-experiment-rebuild"
TRANSUNET_DATA = WORKSPACE_ROOT / "work" / "datasets" / "TransUNetDrive" / "prepared"
TRANSUNET_LISTS = TRANSUNET_DATA / "lists"
PRETRAINED_MODEL = WORKSPACE_ROOT / "work" / "models" / "vit_checkpoint" / "imagenet21k" / "R50+ViT-B_16.npz"
VENV_PYTHON = WORKSPACE_ROOT / "work" / "venvs" / "transunet" / "Scripts" / "python.exe"
QUICK_TRAIN_SNAPSHOT = WORKSPACE_ROOT / "work" / "training_runs" / "official_synapse_cuda_quick"
STAGE_TRAIN_SNAPSHOT = WORKSPACE_ROOT / "work" / "training_runs" / "official_synapse_cuda_stage"
FULL_TRAIN_SNAPSHOT = WORKSPACE_ROOT / "work" / "training_runs" / "official_synapse_cuda_full"
CONFIGURED_TRANSUNET_SNAPSHOT = WORKSPACE_ROOT / "work" / "training_runs" / "transunet_r50_official_synapse_configured"
CONFIGURED_VNET_SNAPSHOT = WORKSPACE_ROOT / "work" / "training_runs" / "vnet_baseline_official_synapse_configured"
CONFIGURED_TRANSUNET_SNAPSHOTS = {
    "transunet_r50": CONFIGURED_TRANSUNET_SNAPSHOT,
    "transunet_se": WORKSPACE_ROOT / "work" / "training_runs" / "transunet_se_official_synapse_configured",
    "transunet_eca": WORKSPACE_ROOT / "work" / "training_runs" / "transunet_eca_official_synapse_configured",
    "transunet_attention_skip": WORKSPACE_ROOT
    / "work"
    / "training_runs"
    / "transunet_attention_skip_official_synapse_configured",
    "transunet_attention_skip_focal": WORKSPACE_ROOT
    / "work"
    / "training_runs"
    / "transunet_attention_skip_focal_official_synapse_configured",
}
FINAL_EVAL_SNAPSHOT = WORKSPACE_ROOT / "work" / "evaluation_runs" / "official_synapse_cuda_full"
FINAL_EVAL_METRICS = FINAL_EVAL_SNAPSHOT / "final_validation_metrics.json"
CONFIGURED_TRAINING_JOBS = {
    "train_configured_vnet_baseline_cuda": "vnet_baseline",
    "train_configured_transunet_r50_cuda": "transunet_r50",
    "train_configured_transunet_se_cuda": "transunet_se",
    "train_configured_transunet_eca_cuda": "transunet_eca",
    "train_configured_transunet_attention_skip_cuda": "transunet_attention_skip",
    "train_configured_transunet_attention_skip_focal_cuda": "transunet_attention_skip_focal",
}
CONFIGURED_EVALUATION_JOBS = {
    "eval_configured_vnet_baseline_cuda": "vnet_baseline",
    "eval_configured_transunet_r50_cuda": "transunet_r50",
    "eval_configured_transunet_se_cuda": "transunet_se",
    "eval_configured_transunet_eca_cuda": "transunet_eca",
    "eval_configured_transunet_attention_skip_cuda": "transunet_attention_skip",
    "eval_configured_transunet_attention_skip_focal_cuda": "transunet_attention_skip_focal",
}
CONFIGURED_MODEL_LABELS = {
    "vnet_baseline": "V-Net baseline",
    "transunet_r50": "TransUNet_R50",
    "transunet_se": "SE-TransUNet_R50",
    "transunet_eca": "ECA-TransUNet_R50",
    "transunet_attention_skip": "Attention Skip TransUNet_R50",
    "transunet_attention_skip_focal": "Attention Skip + Focal Loss TransUNet_R50",
}
CONFIGURED_EVALUATION_LOG_DIRS = {
    model: WORKSPACE_ROOT / "work" / "evaluation_runs" / snapshot.name
    for model, snapshot in {
        "vnet_baseline": CONFIGURED_VNET_SNAPSHOT,
        **CONFIGURED_TRANSUNET_SNAPSHOTS,
    }.items()
}
ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
LOSS_LINE_RE = re.compile(
    r"(?:\[(?P<time>[^\]]+)\]\s*)?iteration\s+(?P<iteration>\d+)\s*:\s*loss\s*:\s*(?P<loss>[-+0-9.eE]+)"
    r"(?:,\s*loss_ce:\s*(?P<loss_ce>[-+0-9.eE]+))?"
    r"(?:,\s*loss_dice:\s*(?P<loss_dice>[-+0-9.eE]+))?"
)
MAX_ITERATIONS_RE = re.compile(
    r"(?P<steps_per_epoch>\d+)\s+iterations\s+per\s+epoch\.\s+(?P<max_iterations>\d+)\s+max\s+iterations",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class JobSpec:
    key: str
    label: str
    description: str
    command: list[str]
    cwd: Path
    timeout_seconds: int = 180
    background: bool = False
    log_dir: Path | None = None


def default_python() -> str:
    return str(VENV_PYTHON if VENV_PYTHON.exists() else Path(sys.executable))


def _choice_param(params: dict[str, Any], name: str, default: str, choices: set[str]) -> str:
    value = str(params.get(name, default)).strip()
    return value if value in choices else default


def _int_param(params: dict[str, Any], name: str, default: int, minimum: int, maximum: int) -> int:
    try:
        value = int(str(params.get(name, default)).strip())
    except (TypeError, ValueError):
        value = default
    return max(minimum, min(maximum, value))


def _float_param(params: dict[str, Any], name: str, default: float, minimum: float, maximum: float) -> float:
    try:
        value = float(str(params.get(name, default)).strip())
    except (TypeError, ValueError):
        value = default
    return max(minimum, min(maximum, value))


def _bool_param(params: dict[str, Any], name: str, default: bool = False) -> bool:
    value = params.get(name, default)
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def build_configured_training_spec(job_key: str, params: dict[str, Any] | None = None) -> JobSpec:
    params = dict(params or {})
    if job_key not in CONFIGURED_TRAINING_JOBS:
        raise ValueError(f"Unsupported configured training job: {job_key}")

    model = _choice_param(
        params,
        "model",
        CONFIGURED_TRAINING_JOBS[job_key],
        set(CONFIGURED_TRAINING_JOBS.values()),
    )
    if model != CONFIGURED_TRAINING_JOBS[job_key]:
        job_key = next(key for key, option in CONFIGURED_TRAINING_JOBS.items() if option == model)

    run_mode = _choice_param(params, "run_mode", "start", {"start", "dry_run"})
    dry_run = run_mode == "dry_run" or _bool_param(params, "dry_run", False)
    device = _choice_param(params, "device", "cuda", {"cuda", "cpu"})
    train_slice_limit = _int_param(params, "train_slice_limit", 1000, 1, 100000)
    max_epochs = _int_param(params, "max_epochs", 50, 1, 300)
    batch_size = _int_param(params, "batch_size", 1, 1, 32)
    num_workers = _int_param(params, "num_workers", 0, 0, 16)
    checkpoint_interval = _int_param(params, "checkpoint_interval", 1, 1, 100)
    progress_interval = _int_param(params, "progress_interval", 10, 1, 1000)
    seed = _int_param(params, "seed", 2026, 0, 999999)
    base_lr = _float_param(params, "base_lr", 0.001, 0.000001, 1.0)
    python = default_python()

    if model == "vnet_baseline":
        log_dir = CONFIGURED_VNET_SNAPSHOT
        command = [
            python,
            str(EXPERIMENT_ROOT / "scripts" / "train_vnet_baseline.py"),
            "--dataset-root",
            str(TRANSUNET_DATA),
            "--list-dir",
            str(TRANSUNET_LISTS),
            "--num-classes",
            "9",
            "--device",
            device,
            "--max-epochs",
            str(max_epochs),
            "--train-slice-limit",
            str(train_slice_limit),
            "--batch-size",
            str(batch_size),
            "--base-lr",
            str(base_lr),
            "--seed",
            str(seed),
            "--checkpoint-interval",
            str(checkpoint_interval),
            "--progress-interval",
            str(progress_interval),
            "--num-workers",
            str(num_workers),
            "--snapshot-path",
            str(log_dir),
        ]
        label = "V-Net baseline 训练"
        description = "按页面参数训练 V-Net baseline；默认使用 1000 个训练切片和 50 epochs。"
        cwd = WORKSPACE_ROOT
    else:
        log_dir = CONFIGURED_TRANSUNET_SNAPSHOTS[model]
        command = [
            python,
            "train.py",
            "--dataset",
            "OfficialSynapse",
            "--root_path",
            str(TRANSUNET_DATA),
            "--list_dir",
            str(TRANSUNET_LISTS),
            "--pretrained_path",
            str(PRETRAINED_MODEL),
            "--num_classes",
            "9",
            "--device",
            device,
            "--max_epochs",
            str(max_epochs),
            "--train_slice_limit",
            str(train_slice_limit),
            "--checkpoint_interval",
            str(checkpoint_interval),
            "--progress_interval",
            str(progress_interval),
            "--batch_size",
            str(batch_size),
            "--n_gpu",
            "1",
            "--num_workers",
            str(num_workers),
            "--base_lr",
            str(base_lr),
            "--seed",
            str(seed),
            "--model_variant",
            model,
            "--snapshot_path",
            str(log_dir),
        ]
        label = "TransUNet_R50 训练"
        description = "按页面参数训练 TransUNet_R50；支持限制训练切片数量。"
        cwd = EXPERIMENT_ROOT

    if dry_run:
        command.append("--dry-run" if model == "vnet_baseline" else "--dry_run")

    return JobSpec(
        key=job_key,
        label=label,
        description=description,
        command=command,
        cwd=cwd,
        timeout_seconds=120 if dry_run else 86400,
        background=not dry_run,
        log_dir=log_dir,
    )


def build_configured_evaluation_spec(job_key: str, params: dict[str, Any] | None = None) -> JobSpec:
    params = dict(params or {})
    if job_key not in CONFIGURED_EVALUATION_JOBS:
        raise ValueError(f"Unsupported configured evaluation job: {job_key}")

    model = _choice_param(
        params,
        "model",
        CONFIGURED_EVALUATION_JOBS[job_key],
        set(CONFIGURED_EVALUATION_JOBS.values()),
    )
    if model != CONFIGURED_EVALUATION_JOBS[job_key]:
        job_key = next(key for key, option in CONFIGURED_EVALUATION_JOBS.items() if option == model)

    run_mode = _choice_param(params, "run_mode", "evaluate", {"evaluate", "dry_run"})
    dry_run = run_mode == "dry_run" or _bool_param(params, "dry_run", False)
    device = _choice_param(params, "device", "cuda", {"cuda", "cpu"})
    max_epochs = _int_param(params, "max_epochs", 50, 1, 300)
    batch_size = _int_param(params, "batch_size", 1, 1, 32)
    seed = _int_param(params, "seed", 2026, 0, 999999)
    base_lr = _float_param(params, "base_lr", 0.001, 0.000001, 1.0)
    python = default_python()
    log_dir = CONFIGURED_EVALUATION_LOG_DIRS[model]
    command = [
        python,
        "-m",
        "vit_medseg_lab.evaluation_jobs",
        "--model",
        model,
        "--device",
        device,
        "--max-epochs",
        str(max_epochs),
        "--batch-size",
        str(batch_size),
        "--base-lr",
        str(base_lr),
        "--seed",
        str(seed),
    ]
    if dry_run:
        command.append("--dry-run")

    label = f"{CONFIGURED_MODEL_LABELS[model]} 评估"
    description = "按当前页面选择的模型加载最新权重，计算 Dice/IoU/HD95，并自动刷新排行、报告和已执行记录。"
    return JobSpec(
        key=job_key,
        label=label,
        description=description,
        command=command,
        cwd=PACKAGE_ROOT,
        timeout_seconds=120 if dry_run else 86400,
        background=not dry_run,
        log_dir=log_dir,
    )


def build_job_specs() -> dict[str, JobSpec]:
    python = default_python()
    specs = {
        "train_configured_vnet_baseline_cuda": build_configured_training_spec(
            "train_configured_vnet_baseline_cuda",
            {"model": "vnet_baseline", "run_mode": "start"},
        ),
        "train_configured_transunet_r50_cuda": build_configured_training_spec(
            "train_configured_transunet_r50_cuda",
            {"model": "transunet_r50", "run_mode": "start"},
        ),
        "train_configured_transunet_se_cuda": build_configured_training_spec(
            "train_configured_transunet_se_cuda",
            {"model": "transunet_se", "run_mode": "start"},
        ),
        "train_configured_transunet_eca_cuda": build_configured_training_spec(
            "train_configured_transunet_eca_cuda",
            {"model": "transunet_eca", "run_mode": "start"},
        ),
        "train_configured_transunet_attention_skip_cuda": build_configured_training_spec(
            "train_configured_transunet_attention_skip_cuda",
            {"model": "transunet_attention_skip", "run_mode": "start"},
        ),
        "train_configured_transunet_attention_skip_focal_cuda": build_configured_training_spec(
            "train_configured_transunet_attention_skip_focal_cuda",
            {"model": "transunet_attention_skip_focal", "run_mode": "start"},
        ),
        "eval_configured_vnet_baseline_cuda": build_configured_evaluation_spec(
            "eval_configured_vnet_baseline_cuda",
            {"model": "vnet_baseline", "run_mode": "evaluate"},
        ),
        "eval_configured_transunet_r50_cuda": build_configured_evaluation_spec(
            "eval_configured_transunet_r50_cuda",
            {"model": "transunet_r50", "run_mode": "evaluate"},
        ),
        "eval_configured_transunet_se_cuda": build_configured_evaluation_spec(
            "eval_configured_transunet_se_cuda",
            {"model": "transunet_se", "run_mode": "evaluate"},
        ),
        "eval_configured_transunet_eca_cuda": build_configured_evaluation_spec(
            "eval_configured_transunet_eca_cuda",
            {"model": "transunet_eca", "run_mode": "evaluate"},
        ),
        "eval_configured_transunet_attention_skip_cuda": build_configured_evaluation_spec(
            "eval_configured_transunet_attention_skip_cuda",
            {"model": "transunet_attention_skip", "run_mode": "evaluate"},
        ),
        "eval_configured_transunet_attention_skip_focal_cuda": build_configured_evaluation_spec(
            "eval_configured_transunet_attention_skip_focal_cuda",
            {"model": "transunet_attention_skip_focal", "run_mode": "evaluate"},
        ),
        "inspect_official_synapse": JobSpec(
            key="inspect_official_synapse",
            label="检查官方 Synapse 数据",
            description="读取 train/test 列表并检查 npz/h5 文件完整性。",
            command=[
                python,
                str(EXPERIMENT_ROOT / "scripts" / "inspect_dataset.py"),
                "--root",
                str(TRANSUNET_DATA),
                "--list-dir",
                str(TRANSUNET_LISTS),
                "--json",
            ],
            cwd=WORKSPACE_ROOT,
            timeout_seconds=90,
        ),
        "check_cuda": JobSpec(
            key="check_cuda",
            label="CUDA 状态检查",
            description="检查 NVIDIA 驱动、nvidia-smi 和当前 Python 环境中的 PyTorch CUDA 可用性。",
            command=[
                python,
                str(EXPERIMENT_ROOT / "scripts" / "check_cuda.py"),
                "--json",
            ],
            cwd=WORKSPACE_ROOT,
            timeout_seconds=60,
        ),
        "infer_official_synapse": JobSpec(
            key="infer_official_synapse",
            label="执行真实前向推理",
            description="加载 R50+ViT-B_16 权重并对真实 Synapse/BTCV 切片跑一次模型前向。",
            command=[
                python,
                str(EXPERIMENT_ROOT / "scripts" / "smoke_model_forward.py"),
                "--dataset-root",
                str(TRANSUNET_DATA),
                "--list-dir",
                str(TRANSUNET_LISTS),
                "--model-path",
                str(PRETRAINED_MODEL),
                "--num-classes",
                "9",
                "--device",
                "cpu",
                "--json",
            ],
            cwd=WORKSPACE_ROOT,
            timeout_seconds=240,
        ),
        "infer_official_synapse_cuda": JobSpec(
            key="infer_official_synapse_cuda",
            label="CUDA 真实前向推理",
            description="在 CUDA 上加载 R50+ViT-B_16 权重并对真实 Synapse/BTCV 切片跑一次模型前向。",
            command=[
                python,
                str(EXPERIMENT_ROOT / "scripts" / "smoke_model_forward.py"),
                "--dataset-root",
                str(TRANSUNET_DATA),
                "--list-dir",
                str(TRANSUNET_LISTS),
                "--model-path",
                str(PRETRAINED_MODEL),
                "--num-classes",
                "9",
                "--device",
                "cuda",
                "--json",
            ],
            cwd=WORKSPACE_ROOT,
            timeout_seconds=240,
        ),
        "train_step_official_synapse": JobSpec(
            key="train_step_official_synapse",
            label="执行真实单步训练",
            description="用真实 Synapse/BTCV 切片在 CPU 上完成一次 forward/backward/optimizer step。",
            command=[
                python,
                str(EXPERIMENT_ROOT / "scripts" / "smoke_train_step.py"),
                "--dataset-root",
                str(TRANSUNET_DATA),
                "--list-dir",
                str(TRANSUNET_LISTS),
                "--model-path",
                str(PRETRAINED_MODEL),
                "--num-classes",
                "9",
                "--device",
                "cpu",
                "--json",
            ],
            cwd=WORKSPACE_ROOT,
            timeout_seconds=300,
        ),
        "train_step_official_synapse_cuda": JobSpec(
            key="train_step_official_synapse_cuda",
            label="CUDA 真实单步训练",
            description="用真实 Synapse/BTCV 切片在 CUDA 上完成一次 forward/backward/optimizer step。",
            command=[
                python,
                str(EXPERIMENT_ROOT / "scripts" / "smoke_train_step.py"),
                "--dataset-root",
                str(TRANSUNET_DATA),
                "--list-dir",
                str(TRANSUNET_LISTS),
                "--model-path",
                str(PRETRAINED_MODEL),
                "--num-classes",
                "9",
                "--device",
                "cuda",
                "--json",
            ],
            cwd=WORKSPACE_ROOT,
            timeout_seconds=300,
        ),
        "train_quick_official_synapse_cuda": JobSpec(
            key="train_quick_official_synapse_cuda",
            label="CUDA 快速训练",
            description="启动训练入口，在 CUDA 上跑 2 个 optimizer step 并保存权重文件。",
            command=[
                python,
                "train.py",
                "--dataset",
                "OfficialSynapse",
                "--root_path",
                str(TRANSUNET_DATA),
                "--list_dir",
                str(TRANSUNET_LISTS),
                "--pretrained_path",
                str(PRETRAINED_MODEL),
                "--num_classes",
                "9",
                "--device",
                "cuda",
                "--max_epochs",
                "1",
                "--max_train_steps",
                "2",
                "--progress_interval",
                "1",
                "--batch_size",
                "1",
                "--n_gpu",
                "1",
                "--num_workers",
                "0",
                "--base_lr",
                "0.001",
                "--seed",
                "2026",
                "--snapshot_path",
                str(QUICK_TRAIN_SNAPSHOT),
            ],
            cwd=EXPERIMENT_ROOT,
            timeout_seconds=900,
        ),
        "train_stage_official_synapse_cuda": JobSpec(
            key="train_stage_official_synapse_cuda",
            label="CUDA 阶段训练",
            description="后台启动 CUDA 阶段训练，默认 1000 个 optimizer step，用于训练流程检查和指标归档。",
            command=[
                python,
                "train.py",
                "--dataset",
                "OfficialSynapse",
                "--root_path",
                str(TRANSUNET_DATA),
                "--list_dir",
                str(TRANSUNET_LISTS),
                "--pretrained_path",
                str(PRETRAINED_MODEL),
                "--num_classes",
                "9",
                "--device",
                "cuda",
                "--max_epochs",
                "50",
                "--max_train_steps",
                "1000",
                "--checkpoint_interval",
                "1",
                "--progress_interval",
                "10",
                "--batch_size",
                "1",
                "--n_gpu",
                "1",
                "--num_workers",
                "0",
                "--base_lr",
                "0.001",
                "--seed",
                "2026",
                "--snapshot_path",
                str(STAGE_TRAIN_SNAPSHOT),
            ],
            cwd=EXPERIMENT_ROOT,
            timeout_seconds=7200,
            background=True,
            log_dir=STAGE_TRAIN_SNAPSHOT,
        ),
        "train_full_official_synapse_cuda": JobSpec(
            key="train_full_official_synapse_cuda",
            label="CUDA 全量长训（慎用）",
            description="后台启动 CUDA 完整训练，50 epochs，每 10 个 epoch 保存一次权重文件，耗时较长。",
            command=[
                python,
                "train.py",
                "--dataset",
                "OfficialSynapse",
                "--root_path",
                str(TRANSUNET_DATA),
                "--list_dir",
                str(TRANSUNET_LISTS),
                "--pretrained_path",
                str(PRETRAINED_MODEL),
                "--num_classes",
                "9",
                "--device",
                "cuda",
                "--max_epochs",
                "50",
                "--checkpoint_interval",
                "10",
                "--progress_interval",
                "10",
                "--batch_size",
                "1",
                "--n_gpu",
                "1",
                "--num_workers",
                "0",
                "--base_lr",
                "0.001",
                "--seed",
                "2026",
                "--snapshot_path",
                str(FULL_TRAIN_SNAPSHOT),
            ],
            cwd=EXPERIMENT_ROOT,
            timeout_seconds=86400,
            background=True,
            log_dir=FULL_TRAIN_SNAPSHOT,
        ),
        "eval_final_official_synapse_cuda": JobSpec(
            key="eval_final_official_synapse_cuda",
            label="最终模型评估",
            description="加载 CUDA 全量训练的 epoch_49.pth，在官方 Synapse 验证体上计算 Dice、IoU 和 HD95。",
            command=[
                python,
                "test.py",
                "--dataset",
                "OfficialSynapse",
                "--volume_path",
                str(TRANSUNET_DATA),
                "--list_dir",
                str(TRANSUNET_LISTS),
                "--num_classes",
                "9",
                "--max_epochs",
                "50",
                "--batch_size",
                "1",
                "--base_lr",
                "0.001",
                "--seed",
                "2026",
                "--snapshot_path",
                str(FULL_TRAIN_SNAPSHOT),
                "--metrics_output",
                str(FINAL_EVAL_METRICS),
            ],
            cwd=EXPERIMENT_ROOT,
            timeout_seconds=7200,
            background=True,
            log_dir=FINAL_EVAL_SNAPSHOT,
        ),
        "train_dry_run_official_synapse": JobSpec(
            key="train_dry_run_official_synapse",
            label="训练入口预检",
            description="检查训练入口、数据路径、类别数、预训练权重路径和 snapshot 路径。",
            command=[
                python,
                "train.py",
                "--dry_run",
                "--dataset",
                "OfficialSynapse",
                "--root_path",
                str(TRANSUNET_DATA),
                "--list_dir",
                str(TRANSUNET_LISTS),
                "--pretrained_path",
                str(PRETRAINED_MODEL),
            ],
            cwd=EXPERIMENT_ROOT,
            timeout_seconds=90,
        ),
        "test_dry_run_official_synapse": JobSpec(
            key="test_dry_run_official_synapse",
            label="测试入口预检",
            description="检查验证/推理入口、volume 路径、列表路径和类别数。",
            command=[
                python,
                "test.py",
                "--dry_run",
                "--dataset",
                "OfficialSynapse",
                "--volume_path",
                str(TRANSUNET_DATA),
                "--list_dir",
                str(TRANSUNET_LISTS),
            ],
            cwd=EXPERIMENT_ROOT,
            timeout_seconds=90,
        ),
    }
    return specs


def _is_process_running(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        completed = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
            text=True,
            encoding="utf-8",
            errors="replace",
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        return str(pid) in completed.stdout
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _running_background_job(specs: dict[str, JobSpec], exclude_key: str) -> dict[str, Any] | None:
    for candidate in specs.values():
        if candidate.key == exclude_key or not candidate.background or candidate.log_dir is None:
            continue
        pid_file = candidate.log_dir / "pid.txt"
        if not pid_file.exists():
            continue
        try:
            pid = int(pid_file.read_text(encoding="utf-8").strip())
        except ValueError:
            continue
        if _is_process_running(pid):
            return {
                "key": candidate.key,
                "label": candidate.label,
                "pid": pid,
                "pid_file": str(pid_file),
                "stdout_log": str(candidate.log_dir / "stdout.log"),
                "stderr_log": str(candidate.log_dir / "stderr.log"),
            }
    return None


def _start_background_job(spec: JobSpec, start: float, specs: dict[str, JobSpec] | None = None) -> dict[str, Any]:
    all_specs = specs or {spec.key: spec}
    log_dir = spec.log_dir or spec.cwd
    log_dir.mkdir(parents=True, exist_ok=True)
    pid_file = log_dir / "pid.txt"
    stdout_log = log_dir / "stdout.log"
    stderr_log = log_dir / "stderr.log"

    if pid_file.exists():
        try:
            existing_pid = int(pid_file.read_text(encoding="utf-8").strip())
        except ValueError:
            existing_pid = 0
        if _is_process_running(existing_pid):
            return {
                "ok": True,
                "job": spec.key,
                "label": spec.label,
                "description": spec.description,
                "command": spec.command,
                "cwd": str(spec.cwd),
                "returncode": None,
                "duration_seconds": round(time.perf_counter() - start, 3),
                "background": True,
                "already_running": True,
                "pid": existing_pid,
                "pid_file": str(pid_file),
                "stdout_log": str(stdout_log),
                "stderr_log": str(stderr_log),
                "stdout": f"Background task is already running. PID: {existing_pid}\n",
                "stderr": "",
            }

    running_job = _running_background_job(all_specs, exclude_key=spec.key)
    if running_job is not None:
        return {
            "ok": False,
            "job": spec.key,
            "label": spec.label,
            "description": spec.description,
            "command": spec.command,
            "cwd": str(spec.cwd),
            "returncode": None,
            "duration_seconds": round(time.perf_counter() - start, 3),
            "background": True,
            "blocked_by_running_job": True,
            "blocking_job": running_job["key"],
            "blocking_label": running_job["label"],
            "blocking_pid": running_job["pid"],
            "monitor_job": running_job["key"],
            "pid_file": running_job["pid_file"],
            "stdout_log": running_job["stdout_log"],
            "stderr_log": running_job["stderr_log"],
            "stdout": (
                "Another CUDA background job is already running. "
                f"Job: {running_job['label']} ({running_job['key']}), PID: {running_job['pid']}. "
                "The new job was not started.\n"
            ),
            "stderr": "",
            "error": "已有 CUDA 训练正在运行，本次未启动新的训练进程。",
        }

    creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
    with stdout_log.open("w", encoding="utf-8") as stdout_file, stderr_log.open("w", encoding="utf-8") as stderr_file:
        stdout_file.write(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] start {' '.join(spec.command)}\n")
        stdout_file.flush()
        process = subprocess.Popen(
            spec.command,
            cwd=spec.cwd,
            stdout=stdout_file,
            stderr=stderr_file,
            creationflags=creationflags,
        )

    pid_file.write_text(str(process.pid), encoding="utf-8")
    return {
        "ok": True,
        "job": spec.key,
        "label": spec.label,
        "description": spec.description,
        "command": spec.command,
        "cwd": str(spec.cwd),
        "returncode": None,
        "duration_seconds": round(time.perf_counter() - start, 3),
        "background": True,
        "already_running": False,
        "pid": process.pid,
        "pid_file": str(pid_file),
        "stdout_log": str(stdout_log),
        "stderr_log": str(stderr_log),
        "stdout": f"Started background task. PID: {process.pid}\nstdout: {stdout_log}\nstderr: {stderr_log}\n",
        "stderr": "",
    }


def _tail_text(path: Path, max_bytes: int = 20000) -> str:
    if not path.exists():
        return ""
    with path.open("rb") as handle:
        handle.seek(0, os.SEEK_END)
        size = handle.tell()
        handle.seek(max(size - max_bytes, 0), os.SEEK_SET)
        data = handle.read()
    return data.decode("utf-8", errors="replace")


def _head_text(path: Path, max_bytes: int = 20000) -> str:
    if not path.exists():
        return ""
    with path.open("rb") as handle:
        data = handle.read(max_bytes)
    return data.decode("utf-8", errors="replace")


def _to_float(value: Any) -> float | None:
    try:
        text = str(value).strip()
        if not text or text.upper() in {"N/A", "NA", "[N/A]"}:
            return None
        return float(text)
    except (TypeError, ValueError):
        return None


def _to_int(value: Any) -> int | None:
    number = _to_float(value)
    return int(number) if number is not None else None


def _clean_stderr_tail(text: str) -> tuple[str, int]:
    cleaned_lines: list[str] = []
    suppressed = 0
    for raw_line in text.replace("\r", "\n").splitlines():
        line = ANSI_ESCAPE_RE.sub("", raw_line).strip()
        if not line:
            continue
        looks_like_tqdm = (
            "%|" in line
            or "it/s" in line
            or "s/it" in line
            or ("|" in line and re.search(r"\b\d+/\d+\b", line) is not None)
        )
        if looks_like_tqdm:
            suppressed += 1
            continue
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines[-80:]), suppressed


def _parse_loss_events(text: str, limit: int = 200) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for match in LOSS_LINE_RE.finditer(text):
        event: dict[str, Any] = {
            "event": "iteration",
            "time": match.group("time") or "",
            "iteration": int(match.group("iteration")),
            "loss": _to_float(match.group("loss")),
            "loss_ce": _to_float(match.group("loss_ce")),
        }
        loss_dice = _to_float(match.group("loss_dice"))
        if loss_dice is not None:
            event["loss_dice"] = loss_dice
        events.append(event)
    return events[-limit:]


def _parse_log_time_seconds(value: Any) -> float | None:
    text = str(value or "").strip()
    match = re.search(r"(?P<hour>\d{1,2}):(?P<minute>\d{2}):(?P<second>\d{2})(?:\.(?P<millis>\d+))?", text)
    if not match:
        return None
    seconds = (
        int(match.group("hour")) * 3600
        + int(match.group("minute")) * 60
        + int(match.group("second"))
    )
    millis = match.group("millis")
    if millis:
        seconds += float("0." + millis)
    return float(seconds)


def _training_metadata(text: str) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    max_match = MAX_ITERATIONS_RE.search(text)
    if max_match:
        metadata["steps_per_epoch"] = int(max_match.group("steps_per_epoch"))
        metadata["max_iterations"] = int(max_match.group("max_iterations"))

    first_loss = LOSS_LINE_RE.search(text)
    if first_loss:
        metadata["first_iteration"] = int(first_loss.group("iteration"))
        first_seconds = _parse_log_time_seconds(first_loss.group("time"))
        if first_seconds is not None:
            metadata["first_time_seconds"] = first_seconds
    return metadata


def _enrich_progress_events(events: list[dict[str, Any]], metadata: dict[str, Any]) -> list[dict[str, Any]]:
    max_iterations = _to_int(metadata.get("max_iterations"))
    steps_per_epoch = _to_int(metadata.get("steps_per_epoch"))
    enriched: list[dict[str, Any]] = []
    for event in events:
        current = dict(event)
        if max_iterations is not None and "max_iterations" not in current:
            current["max_iterations"] = max_iterations
        if steps_per_epoch and "epoch" not in current:
            iteration = _to_int(current.get("iteration"))
            if iteration is not None:
                current["epoch"] = max(1, (iteration - 1) // steps_per_epoch + 1)
        enriched.append(current)
    return enriched


def _elapsed_from_progress(latest: dict[str, Any], metadata: dict[str, Any]) -> float | None:
    elapsed = _to_float(latest.get("elapsed_seconds"))
    if elapsed is not None and elapsed > 0:
        return elapsed

    first_seconds = _to_float(metadata.get("first_time_seconds"))
    latest_seconds = _parse_log_time_seconds(latest.get("time"))
    if first_seconds is None or latest_seconds is None:
        return None
    if latest_seconds < first_seconds:
        latest_seconds += 24 * 3600
    elapsed = latest_seconds - first_seconds
    return elapsed if elapsed > 0 else None


def _normalise_progress_event(event: dict[str, Any]) -> dict[str, Any] | None:
    if event.get("event") not in {None, "iteration"}:
        return None
    iteration = _to_int(event.get("iteration"))
    if iteration is None:
        return None
    normalised: dict[str, Any] = {
        "event": "iteration",
        "time": str(event.get("time") or event.get("timestamp") or ""),
        "epoch": _to_int(event.get("epoch")),
        "max_epochs": _to_int(event.get("max_epochs")),
        "iteration": iteration,
        "max_iterations": _to_int(event.get("max_iterations")),
        "loss": _to_float(event.get("loss")),
        "loss_ce": _to_float(event.get("loss_ce")),
        "loss_dice": _to_float(event.get("loss_dice")),
        "lr": _to_float(event.get("lr")),
        "elapsed_seconds": _to_float(event.get("elapsed_seconds")),
    }
    return {key: value for key, value in normalised.items() if value is not None}


def _read_progress_events(log_dir: Path, stdout_tail: str, metadata: dict[str, Any], limit: int = 200) -> list[dict[str, Any]]:
    progress_path = log_dir / "progress.jsonl"
    events: list[dict[str, Any]] = []
    if progress_path.exists():
        for line in _tail_text(progress_path, max_bytes=2_000_000).splitlines():
            try:
                loaded = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(loaded, dict):
                event = _normalise_progress_event(loaded)
                if event is not None:
                    events.append(event)
    if events:
        return _enrich_progress_events(events[-limit:], metadata)

    log_path = log_dir / "log.txt"
    log_text = _head_text(log_path, max_bytes=20_000) + "\n" + _tail_text(log_path, max_bytes=300_000)
    log_events = _parse_loss_events(log_text, limit=limit)
    if log_events:
        return _enrich_progress_events(log_events, metadata)
    return _enrich_progress_events(_parse_loss_events(stdout_tail, limit=limit), metadata)


def _progress_summary(log_dir: Path, stdout_tail: str) -> dict[str, Any]:
    log_path = log_dir / "log.txt"
    metadata_text = _head_text(log_path, max_bytes=20_000) + "\n" + _tail_text(log_path, max_bytes=300_000) + "\n" + stdout_tail
    metadata = _training_metadata(metadata_text)
    events = _read_progress_events(log_dir, stdout_tail, metadata)
    latest = events[-1] if events else None
    max_iterations = _to_float((latest or {}).get("max_iterations")) or _to_float(metadata.get("max_iterations"))
    elapsed_seconds: float | None = None
    iterations_per_second: float | None = None
    eta_seconds: float | None = None
    estimated_finish_time: str | None = None
    progress_percent: float | None = None
    if latest:
        iteration = _to_float(latest.get("iteration"))
        if iteration is not None and max_iterations and max_iterations > 0:
            progress_percent = round(min(iteration / max_iterations * 100.0, 100.0), 1)
        elapsed_seconds = _elapsed_from_progress(latest, metadata)
        first_iteration = _to_float(metadata.get("first_iteration")) or 1.0
        completed_iterations = iteration - first_iteration + 1 if iteration is not None else None
        if elapsed_seconds and completed_iterations and completed_iterations > 0:
            iterations_per_second = round(completed_iterations / elapsed_seconds, 4)
        if iterations_per_second and max_iterations and iteration is not None and max_iterations > iteration:
            eta_seconds = round((max_iterations - iteration) / iterations_per_second, 1)
            estimated_finish_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time() + eta_seconds))
    return {
        "progress_path": str(log_dir / "progress.jsonl"),
        "event_count": len(events),
        "latest": latest,
        "steps_per_epoch": _to_int(metadata.get("steps_per_epoch")),
        "max_iterations": _to_int(max_iterations),
        "elapsed_seconds": round(elapsed_seconds, 1) if elapsed_seconds is not None else None,
        "iterations_per_second": iterations_per_second,
        "eta_seconds": eta_seconds,
        "estimated_finish_time": estimated_finish_time,
        "progress_percent": progress_percent,
        "loss_series": [
            {
                key: event[key]
                for key in ("iteration", "loss", "loss_ce", "loss_dice", "lr")
                if key in event
            }
            for event in events
            if event.get("loss") is not None
        ],
    }


def _parse_gpu_query_output(text: str) -> list[dict[str, Any]]:
    gpus: list[dict[str, Any]] = []
    for row in csv.reader(text.splitlines()):
        if len(row) < 8:
            continue
        gpus.append(
            {
                "index": _to_int(row[0]),
                "name": row[1].strip(),
                "utilization_percent": _to_float(row[2]),
                "memory_used_mib": _to_float(row[3]),
                "memory_total_mib": _to_float(row[4]),
                "temperature_c": _to_float(row[5]),
                "power_draw_w": _to_float(row[6]),
                "power_limit_w": _to_float(row[7]),
            }
        )
    return gpus


def _parse_gpu_process_output(text: str) -> list[dict[str, Any]]:
    processes: list[dict[str, Any]] = []
    for row in csv.reader(text.splitlines()):
        if len(row) < 3:
            continue
        pid = _to_int(row[0])
        if pid is None:
            continue
        processes.append(
            {
                "pid": pid,
                "process_name": row[1].strip(),
                "used_memory_mib": _to_float(row[2]),
            }
        )
    return processes


def get_gpu_status() -> dict[str, Any]:
    gpu_query = [
        "nvidia-smi",
        "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit",
        "--format=csv,noheader,nounits",
    ]
    process_query = [
        "nvidia-smi",
        "--query-compute-apps=pid,process_name,used_memory",
        "--format=csv,noheader,nounits",
    ]
    try:
        gpu_result = subprocess.run(
            gpu_query,
            text=True,
            encoding="utf-8",
            errors="replace",
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=8,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        return {
            "available": False,
            "gpus": [],
            "processes": [],
            "error": str(exc),
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }

    if gpu_result.returncode != 0:
        return {
            "available": False,
            "gpus": [],
            "processes": [],
            "error": gpu_result.stderr.strip() or "nvidia-smi returned a non-zero exit code.",
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }

    processes: list[dict[str, Any]] = []
    try:
        process_result = subprocess.run(
            process_query,
            text=True,
            encoding="utf-8",
            errors="replace",
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=8,
        )
        if process_result.returncode == 0:
            processes = _parse_gpu_process_output(process_result.stdout)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        processes = []

    return {
        "available": True,
        "gpus": _parse_gpu_query_output(gpu_result.stdout),
        "processes": processes,
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def _checkpoint_summaries(log_dir: Path) -> list[dict[str, Any]]:
    if not log_dir.exists():
        return []
    checkpoints = sorted(log_dir.glob("*.pth"), key=lambda item: item.stat().st_mtime, reverse=True)
    return [
        {
            "name": checkpoint.name,
            "path": str(checkpoint),
            "size_bytes": checkpoint.stat().st_size,
            "modified_time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(checkpoint.stat().st_mtime)),
        }
        for checkpoint in checkpoints
    ]


def get_job_status(job_key: str) -> dict[str, Any]:
    specs = build_job_specs()
    if job_key not in specs:
        return {
            "ok": False,
            "job": job_key,
            "error": f"Unknown job: {job_key}",
            "available_jobs": list(specs),
        }

    spec = specs[job_key]
    log_dir = spec.log_dir or spec.cwd
    pid_file = log_dir / "pid.txt"
    stdout_log = log_dir / "stdout.log"
    stderr_log = log_dir / "stderr.log"
    pid: int | None = None
    if pid_file.exists():
        try:
            pid = int(pid_file.read_text(encoding="utf-8").strip())
        except ValueError:
            pid = None

    running = _is_process_running(pid or 0) if pid else False
    stdout_tail = _tail_text(stdout_log)
    raw_stderr_tail = _tail_text(stderr_log)
    stderr_tail, suppressed_stderr_lines = _clean_stderr_tail(raw_stderr_tail)
    return {
        "ok": True,
        "job": spec.key,
        "label": spec.label,
        "description": spec.description,
        "background": spec.background,
        "running": running,
        "pid": pid,
        "pid_file": str(pid_file),
        "stdout_log": str(stdout_log),
        "stderr_log": str(stderr_log),
        "stdout_tail": stdout_tail,
        "stderr_tail": stderr_tail,
        "suppressed_stderr_progress_lines": suppressed_stderr_lines,
        "progress": _progress_summary(log_dir, stdout_tail),
        "checkpoints": _checkpoint_summaries(log_dir),
        "snapshot_path": str(log_dir),
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def get_training_monitor(job_key: str) -> dict[str, Any]:
    status = get_job_status(job_key)
    if not status.get("ok"):
        return status
    status["gpu"] = get_gpu_status()
    return status


def run_job(job_key: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    specs = build_job_specs()
    if job_key in CONFIGURED_TRAINING_JOBS:
        try:
            spec = build_configured_training_spec(job_key, params)
        except ValueError as exc:
            return {
                "ok": False,
                "job": job_key,
                "error": str(exc),
                "available_jobs": list(specs),
            }
        specs[spec.key] = spec
        job_key = spec.key

    if job_key in CONFIGURED_EVALUATION_JOBS:
        try:
            spec = build_configured_evaluation_spec(job_key, params)
        except ValueError as exc:
            return {
                "ok": False,
                "job": job_key,
                "error": str(exc),
                "available_jobs": list(specs),
            }
        specs[spec.key] = spec
        job_key = spec.key

    if job_key not in specs:
        return {
            "ok": False,
            "job": job_key,
            "error": f"Unknown job: {job_key}",
            "available_jobs": list(specs),
        }
    spec = specs[job_key]
    start = time.perf_counter()
    if spec.background:
        return _start_background_job(spec, start, specs)

    try:
        completed = subprocess.run(
            spec.command,
            cwd=spec.cwd,
            text=True,
            encoding="utf-8",
            errors="replace",
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=spec.timeout_seconds,
        )
        duration = time.perf_counter() - start
        return {
            "ok": completed.returncode == 0,
            "job": spec.key,
            "label": spec.label,
            "description": spec.description,
            "command": spec.command,
            "cwd": str(spec.cwd),
            "returncode": completed.returncode,
            "duration_seconds": round(duration, 3),
            "stdout": completed.stdout,
            "stderr": completed.stderr,
        }
    except subprocess.TimeoutExpired as exc:
        duration = time.perf_counter() - start
        return {
            "ok": False,
            "job": spec.key,
            "label": spec.label,
            "description": spec.description,
            "command": spec.command,
            "cwd": str(spec.cwd),
            "returncode": None,
            "duration_seconds": round(duration, 3),
            "stdout": exc.stdout or "",
            "stderr": exc.stderr or "",
            "error": f"Job timed out after {spec.timeout_seconds} seconds.",
        }


class LabRequestHandler(SimpleHTTPRequestHandler):
    server_version = "VitMedSegLab/1.0"

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/jobs":
            jobs = [
                {
                    "key": spec.key,
                    "label": spec.label,
                    "description": spec.description,
                    "timeout_seconds": spec.timeout_seconds,
                    "background": spec.background,
                }
                for spec in build_job_specs().values()
            ]
            self._write_json({"ok": True, "jobs": jobs})
            return
        if parsed.path == "/api/job-status":
            query = parse_qs(parsed.query)
            job = query.get("job", ["train_full_official_synapse_cuda"])[0]
            result = get_job_status(job)
            status = HTTPStatus.OK if result.get("ok") else HTTPStatus.BAD_REQUEST
            self._write_json(result, status=status)
            return
        if parsed.path == "/api/gpu-status":
            self._write_json(get_gpu_status())
            return
        if parsed.path == "/api/training-monitor":
            query = parse_qs(parsed.query)
            job = query.get("job", ["train_full_official_synapse_cuda"])[0]
            result = get_training_monitor(job)
            status = HTTPStatus.OK if result.get("ok") else HTTPStatus.BAD_REQUEST
            self._write_json(result, status=status)
            return
        super().do_GET()

    def do_POST(self) -> None:
        if self.path != "/api/run":
            self.send_error(HTTPStatus.NOT_FOUND, "Unknown API path")
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            job = str(payload.get("job", ""))
            params = payload.get("params", {})
            if not isinstance(params, dict):
                params = {}
        except (json.JSONDecodeError, UnicodeDecodeError):
            self._write_json({"ok": False, "error": "Invalid JSON payload."}, status=HTTPStatus.BAD_REQUEST)
            return

        result = run_job(job, params)
        status = HTTPStatus.OK if result.get("ok") else HTTPStatus.BAD_REQUEST
        self._write_json(result, status=status)

    def _write_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def serve_dashboard(host: str, port: int, directory: Path) -> None:
    if not directory.exists():
        raise FileNotFoundError(f"Dashboard directory not found: {directory}")

    class Handler(LabRequestHandler):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, directory=str(directory), **kwargs)

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"Serving MedSeg Lab at http://{host}:{port}/dashboard.html")
    print("API endpoints: GET /api/jobs, POST /api/run")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Server stopped.")
    finally:
        server.server_close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Serve the MedSeg dashboard with local execution APIs.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--directory", default=str(PACKAGE_ROOT / "work"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    serve_dashboard(args.host, args.port, Path(args.directory).resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
