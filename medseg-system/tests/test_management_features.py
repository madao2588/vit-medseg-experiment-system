import csv
import json
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
from pathlib import Path

from vit_medseg_lab.batch import batch_evaluate
from vit_medseg_lab.compare import compare_metric_files
from vit_medseg_lab.dashboard import render_dashboard
from vit_medseg_lab.experiment_log import ExperimentRun, append_run, load_runs, summarize_runs
from vit_medseg_lab.training_artifacts import TrainingArtifact, discover_training_artifacts
from vit_medseg_lab.server import (
    JobSpec,
    build_configured_evaluation_spec,
    build_configured_training_spec,
    build_job_specs,
    get_gpu_status,
    get_job_status,
    get_training_monitor,
    run_job,
)
from vit_medseg_lab.validators import validate_case_directories


class ManagementFeatureTests(unittest.TestCase):
    def test_experiment_log_appends_and_summarizes_runs(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = Path(temp_dir) / "runs.jsonl"
            append_run(
                log_file,
                ExperimentRun(
                    run_id="run-001",
                    project_name="MedSeg",
                    model_name="ECA-TransUNet_R50",
                    dataset_name="Demo",
                    status="completed",
                ),
            )

            runs = load_runs(log_file)

            self.assertEqual(runs[0].run_id, "run-001")
            self.assertEqual(summarize_runs(runs), {"total": 1, "completed": 1})

    def test_training_artifact_discovery_reads_completed_vnet_run(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            run_dir = Path(temp_dir) / "vnet_baseline_official_synapse_configured"
            run_dir.mkdir()
            (run_dir / "progress.jsonl").write_text(
                "\n".join(
                    [
                        '{"event":"start","model":"vnet_baseline","epoch":0,"max_epochs":50,"iteration":0,"max_iterations":50000,"time":"2026-06-02 15:43:52"}',
                        '{"event":"iteration","epoch":50,"iteration":50000,"max_iterations":50000,"loss":0.040404,"time":"2026-06-02 15:55:51"}',
                        '{"event":"finished","iteration":50000,"max_iterations":50000,"time":"2026-06-02 15:55:51"}',
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            (run_dir / "epoch_49.pth").write_bytes(b"checkpoint")

            artifacts = discover_training_artifacts(temp_dir)

            self.assertEqual(len(artifacts), 1)
            self.assertEqual(artifacts[0].model_name, "V-Net baseline")
            self.assertEqual(artifacts[0].status, "training_completed_pending_eval")
            self.assertEqual(artifacts[0].iterations, 50000)

    def test_validate_case_directories_reports_shape_mismatch(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            pred = root / "pred"
            masks = root / "masks"
            pred.mkdir()
            masks.mkdir()
            (pred / "case_001.txt").write_text("1 0\n0 1\n", encoding="utf-8")
            (masks / "case_001.txt").write_text("1 0 1\n0 1 0\n", encoding="utf-8")

            issues = validate_case_directories(pred, masks)

            self.assertEqual(issues[0].code, "shape_mismatch")

    def test_batch_evaluate_and_compare_rank_model_outputs(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            masks = root / "masks"
            pred_root = root / "predictions"
            model_a = pred_root / "model_a"
            model_b = pred_root / "model_b"
            out = root / "out"
            for path in [masks, model_a, model_b]:
                path.mkdir(parents=True)
            (masks / "case_001.txt").write_text("1 1\n0 1\n", encoding="utf-8")
            (model_a / "case_001.txt").write_text("1 1\n0 1\n", encoding="utf-8")
            (model_b / "case_001.txt").write_text("1 0\n0 1\n", encoding="utf-8")

            summaries = batch_evaluate(pred_root, masks, out)
            ranking = compare_metric_files([out / "model_a_metrics.csv", out / "model_b_metrics.csv"])

            self.assertEqual([row["model"] for row in summaries], ["model_a", "model_b"])
            self.assertEqual(ranking[0]["model"], "model_a")
            self.assertGreater(float(ranking[0]["dice"]), float(ranking[1]["dice"]))

    def test_dashboard_renders_model_ranking_and_run_log(self):
        html = render_dashboard(
            title="医学图像分割实验管理与评估软件 V1.0",
            comparison=[
                {"rank": "1", "model": "eca_transunet", "dice": "1.000000", "iou": "1.000000", "hd95": "0.000000"}
            ],
            batch_summary=[],
            runs=[
                ExperimentRun(
                    run_id="demo-001",
                    project_name="MedSeg",
                    model_name="eca_transunet",
                    dataset_name="Demo",
                    status="completed",
                )
            ],
            validation_text="Validation passed: no issues found.",
            report_text="# Demo Report",
        )

        self.assertIn("医学图像分割实验管理与评估软件 V1.0", html)
        self.assertIn("eca_transunet", html)
        self.assertIn('href="#execution"', html)
        self.assertIn('id="page-execution"', html)
        self.assertIn('data-page="execution"', html)
        overview_html = html[html.index('id="page-overview"'):html.index('id="page-tools"')]
        self.assertNotIn("最佳模型", overview_html)
        self.assertNotIn("最佳 Dice", overview_html)
        self.assertNotIn("按当前对比表排序", overview_html)
        self.assertIn("训练监控", overview_html)
        self.assertIn("评估状态", overview_html)
        self.assertIn("已完成", overview_html)
        self.assertIn('id="overview-real-training-status"', html)
        self.assertIn('id="overview-real-training-progress"', html)
        self.assertIn('id="overview-real-checkpoints"', html)
        self.assertIn('id="overview-real-eval-status"', html)
        self.assertIn('id="overview-status-panel"', html)
        self.assertIn('id="overview-training-progress"', html)
        self.assertIn('id="tool-process-panel"', html)
        self.assertIn('id="data-readiness-board"', html)
        self.assertIn('id="ranking-summary-grid"', html)
        self.assertIn('id="run-health-grid"', html)
        self.assertIn('id="report-assets-panel"', html)
        self.assertIn('id="training-status-output"', html)
        self.assertIn('id="refresh-training-status"', html)
        self.assertIn("/api/job-status", html)
        self.assertIn("/api/training-monitor", html)
        self.assertIn('id="gpu-monitor-panel"', html)
        self.assertIn('id="gpu-utilization-value"', html)
        self.assertIn('id="gpu-memory-value"', html)
        self.assertIn('id="training-progress-bar"', html)
        self.assertIn('id="monitor-progress-value"', html)
        self.assertIn('id="monitor-eta-value"', html)
        self.assertIn('id="monitor-speed-value"', html)
        self.assertIn('id="monitor-elapsed-value"', html)
        self.assertIn('id="loss-chart"', html)
        self.assertIn("function renderTrainingMonitor", html)
        self.assertIn("function renderOverviewTrainingSummary", html)
        self.assertIn("function formatDuration", html)
        self.assertIn("function drawLossChart", html)
        self.assertIn("模型排行", html)
        self.assertIn("实验日志", html)
        self.assertIn("操作流程", html)
        self.assertIn("数据资源管理", html)
        self.assertIn("syn10285054", html)
        self.assertIn("R50+ViT-B_16", html)
        self.assertIn("Synapse/BTCV 预处理数据", html)
        self.assertIn("2211 个训练 npz", html)
        self.assertIn("训练前前向检查", html)
        self.assertIn("模型训练管理", html)
        self.assertIn('id="training-config-form"', html)
        self.assertIn('id="training-model"', html)
        self.assertIn('value="vnet_baseline"', html)
        self.assertIn('value="transunet_r50"', html)
        self.assertIn('value="transunet_se"', html)
        self.assertIn('value="transunet_eca"', html)
        self.assertIn('value="transunet_attention_skip"', html)
        self.assertIn('value="transunet_attention_skip_focal"', html)
        self.assertIn('id="train-slice-limit"', html)
        self.assertIn('value="1000"', html)
        self.assertIn('id="max-epochs"', html)
        self.assertIn('value="50"', html)
        self.assertIn('data-run-mode="dry_run"', html)
        self.assertIn('data-run-mode="start"', html)
        self.assertIn('data-run-mode="evaluate"', html)
        self.assertIn('id="evaluate-current-model"', html)
        self.assertIn('id="ranking-eval-model"', html)
        self.assertIn('id="ranking-evaluate-model"', html)
        self.assertIn('data-run-job="eval_configured_transunet_eca_cuda"', html)
        self.assertIn('data-run-job="train_configured_vnet_baseline_cuda"', html)
        self.assertIn('data-run-job="eval_configured_vnet_baseline_cuda"', html)
        self.assertIn("function collectTrainingConfig", html)
        self.assertIn("function collectRankingEvaluationConfig", html)
        self.assertIn("function currentEvaluationJob", html)
        self.assertIn("function updateRankingEvaluationJob", html)
        self.assertIn('button.closest("#ranking-eval-panel")', html)
        self.assertIn("function updateTrainingJobForModel", html)
        self.assertNotIn('data-run-job="infer_official_synapse"', html)
        self.assertNotIn('data-run-job="train_step_official_synapse"', html)
        self.assertNotIn('data-run-job="train_quick_official_synapse_cuda"', html)
        self.assertNotIn('data-run-job="train_full_official_synapse_cuda"', html)
        self.assertIn("建议先运行预检", html)
        self.assertIn("function runBackendJob", html)
        data_page = html[html.index('id="page-data"'):html.index('id="page-execution"')]
        self.assertIn('data-run-job="inspect_official_synapse"', data_page)
        self.assertNotIn('train_configured_', data_page)
        self.assertNotIn('train_full_official_synapse_cuda', data_page)
        self.assertNotIn('train_stage_official_synapse_cuda', data_page)
        self.assertIn("训练前前向检查", html)
        for legacy_text in ["论文", "软著", "老师", "代理", "重建版", "论文模型训练控制台"]:
            self.assertNotIn(legacy_text, html)

    def test_dashboard_falls_back_when_summary_data_sources_are_corrupt(self):
        html = render_dashboard(
            title="医学图像分割实验管理与评估软件 V1.0",
            comparison=[],
            batch_summary=[],
            runs=[],
            validation_text="",
            report_text="",
            summary={
                "project_name": "???????????????",
                "data_sources": [
                    {
                        "dataset": "Official TransUNet Synapse",
                        "role": "??????",
                        "source": "Beckschen/TransUNet README Google Drive project_TransUNet.zip",
                        "records": "2211 train npz, 12 validation h5",
                        "status": "???????????? TransUNet ? V-Net baseline CUDA ??",
                        "links": ["https://github.com/Beckschen/TransUNet"],
                    }
                ],
            },
        )

        data_page = html[html.index('id="page-data"'):html.index('id="page-execution"')]
        self.assertNotIn("????", data_page)
        self.assertNotIn("????", html)
        self.assertIn("公开训练数据", data_page)
        self.assertIn("预训练权重", data_page)
        self.assertIn("医学图像分割实验管理与评估软件", html)

    def test_dashboard_report_includes_training_artifacts_without_metrics(self):
        html = render_dashboard(
            title="医学图像分割实验管理与评估软件 V1.0",
            comparison=[],
            batch_summary=[],
            runs=[],
            report_text="# 真实验证报告\n",
            training_artifacts=[
                TrainingArtifact(
                    run_id="vnet_baseline_official_synapse_configured",
                    model_name="V-Net baseline",
                    dataset_name="OfficialSynapse",
                    status="training_completed_pending_eval",
                    epochs=50,
                    iterations=50000,
                    latest_loss="0.040404",
                    checkpoint_count=50,
                    latest_checkpoint="epoch_49.pth",
                )
            ],
        )

        self.assertIn('id="training-artifacts-panel"', html)
        self.assertIn("V-Net baseline", html)
        self.assertIn("训练完成，待验证评估", html)
        self.assertIn("epoch_49.pth", html)

    def test_dashboard_exposes_interactive_operation_controls(self):
        html = render_dashboard(
            title="医学图像分割实验管理与评估软件 V1.0",
            comparison=[
                {"rank": "1", "model": "eca_transunet", "dice": "0.962100", "iou": "0.927000", "hd95": "1.200000"},
                {"rank": "2", "model": "baseline_unet", "dice": "0.881000", "iou": "0.787000", "hd95": "3.800000"},
            ],
            batch_summary=[],
            runs=[],
            validation_text="Validation passed: no issues found.",
            report_text="# Demo Report",
        )

        self.assertIn('id="model-filter"', html)
        self.assertIn('data-sort="dice"', html)
        self.assertIn('data-sort="iou"', html)
        self.assertIn('data-sort="hd95"', html)
        self.assertIn('id="command-panel"', html)
        self.assertIn("data-copy-command", html)
        self.assertIn('id="csv-input"', html)
        self.assertIn('id="preview-table"', html)
        self.assertIn("function filterRanking", html)
        self.assertIn("function sortRanking", html)
        self.assertIn("function copyCommand", html)
        self.assertIn("function renderCsvPreview", html)

    def test_dashboard_uses_paged_workspace_navigation(self):
        html = render_dashboard(
            title="医学图像分割实验管理与评估软件 V1.0",
            comparison=[
                {"rank": "1", "model": "eca_transunet", "dice": "0.962100", "iou": "0.927000", "hd95": "1.200000"}
            ],
            batch_summary=[],
            runs=[],
            validation_text="Validation passed: no issues found.",
            report_text="# Demo Report",
        )

        self.assertIn('class="page-shell"', html)
        self.assertIn('data-page="overview"', html)
        self.assertIn('data-page="tools"', html)
        self.assertIn('data-page="data"', html)
        self.assertIn('data-page="ranking"', html)
        self.assertIn('data-page="runs"', html)
        self.assertIn('data-page="report"', html)
        self.assertIn('id="page-runs"', html)
        self.assertNotIn('id="runs"', html)
        self.assertNotIn('id="quality"', html)
        self.assertNotIn('id="workflow"', html)
        self.assertIn('class="page-controls"', html)
        self.assertIn('id="page-prev"', html)
        self.assertIn('id="page-next"', html)
        self.assertIn('id="page-indicator"', html)
        self.assertIn("function showPage", html)
        self.assertIn("function movePage", html)
        self.assertIn("hashchange", html)
        self.assertIn("event.preventDefault()", html)
        self.assertIn("window.scrollTo(0, 0)", html)

    def test_dashboard_layout_fills_available_viewport(self):
        html = render_dashboard(
            title="医学图像分割实验管理与评估软件 V1.0",
            comparison=[
                {"rank": "1", "model": "eca_transunet", "dice": "0.962100", "iou": "0.927000", "hd95": "1.200000"}
            ],
            batch_summary=[],
            runs=[],
            validation_text="Validation passed: no issues found.",
            report_text="# Demo Report",
        )

        self.assertIn("max-width: none", html)
        self.assertIn("grid-template-rows: auto minmax(0, 1fr)", html)
        self.assertIn("grid-template-rows: minmax(0, 1fr) auto", html)
        self.assertIn(".page.panel { margin-bottom: 0; }", html)
        self.assertIn(".two-column.fill-page", html)
        self.assertIn("height: 100%", html)
        self.assertIn(".page-nav { grid-template-columns: repeat(auto-fit, minmax(76px, 1fr)); }", html)
        self.assertIn("min-height: calc(100vh - 230px)", html)
        self.assertIn("repeat(auto-fit, minmax(240px, 1fr))", html)
        self.assertIn(".status-card strong", html)
        self.assertIn(".pipeline-strip", html)
        self.assertIn(".readiness-grid", html)
        self.assertIn(".report-material-grid", html)

    def test_dashboard_job_output_wraps_long_training_commands(self):
        html = render_dashboard(
            title="医学图像分割实验管理与评估软件 V1.0",
            comparison=[
                {"rank": "1", "model": "eca_transunet", "dice": "0.962100", "iou": "0.927000", "hd95": "1.200000"}
            ],
            batch_summary=[],
            runs=[],
            validation_text="Validation passed: no issues found.",
            report_text="# Demo Report",
        )

        self.assertIn(".job-output", html)
        self.assertIn("overflow-wrap: anywhere", html)
        self.assertIn("word-break: break-word", html)

    def test_dashboard_exposes_interactive_controls_for_non_execution_pages(self):
        html = render_dashboard(
            title="MedSeg Lab",
            comparison=[
                {"rank": "1", "model": "eca_transunet", "dice": "0.962100", "iou": "0.927000", "hd95": "1.200000"},
                {"rank": "2", "model": "vnet_baseline", "dice": "0.841000", "iou": "0.731000", "hd95": "5.200000"},
            ],
            batch_summary=[],
            runs=[
                ExperimentRun("run-001", "MedSeg", "eca_transunet", "OfficialSynapse", "completed"),
                ExperimentRun("run-002", "MedSeg", "vnet_baseline", "OfficialSynapse", "failed"),
            ],
            validation_text="Validation passed: no issues found.",
            report_text="# Demo Report\nDice: 0.962100",
        )

        for marker in [
            'id="data-source-filter"',
            'id="data-status-filter"',
            'id="data-source-detail"',
            'id="data-command-filter"',
            'id="ranking-detail"',
            'id="dice-threshold"',
            'id="hd95-threshold"',
            'id="copy-selected-ranking"',
            'id="run-filter"',
            'id="run-status-filter"',
            'id="run-detail"',
            'id="report-search"',
            'id="copy-report"',
            'id="report-body"',
            'data-copy-text=',
            'data-navigate="execution"',
            "function filterDataSources",
            "function selectDataSource",
            "function filterCommands",
            "function selectRankingRow",
            "function filterRuns",
            "function selectRunRow",
            "function searchReport",
            "function copyTextValue",
        ]:
            self.assertIn(marker, html)

    def test_local_execution_page_exposes_live_monitor_and_run_history(self):
        html = render_dashboard(
            title="MedSeg Lab",
            comparison=[
                {
                    "rank": "1",
                    "model": "transunet_r50_vit_b16",
                    "dice": "0.409046",
                    "iou": "0.257108",
                    "hd95": "17.208286",
                }
            ],
            batch_summary=[],
            runs=[
                ExperimentRun(
                    "official-synapse-final-eval-epoch49",
                    "MedSeg",
                    "transunet_r50_vit_b16",
                    "OfficialSynapse",
                    "completed",
                ),
                ExperimentRun("baseline-pending", "MedSeg", "vnet_baseline", "OfficialSynapse", "pending"),
            ],
            validation_text="Validation passed: no issues found.",
            report_text="# Demo Report\nDice: 0.409046",
        )
        execution_page = html[html.index('id="page-execution"'):html.index('id="page-ranking"')]

        for marker in [
            'id="monitor-job-select"',
            'id="monitor-auto-refresh"',
            'id="monitor-updated-value"',
            'id="execution-metrics-panel"',
            'id="execution-dice-value"',
            'id="execution-iou-value"',
            'id="execution-hd95-value"',
            'id="execution-run-filter"',
            'id="execution-run-status-filter"',
            'id="execution-run-table"',
            'id="execution-run-detail"',
            'data-execution-run-row="true"',
            'official-synapse-final-eval-epoch49',
            "function selectedMonitorJob",
            "function setupExecutionMonitorControls",
            "function filterExecutionRuns",
            "function selectExecutionRunRow",
            "function renderExecutionMetrics",
        ]:
            self.assertIn(marker, execution_page if marker.startswith('id=') or marker.startswith('data-') or marker.startswith('official') else html)

    def test_local_execution_jobs_are_declared_and_runnable(self):
        specs = build_job_specs()

        self.assertIn("train_configured_vnet_baseline_cuda", specs)
        self.assertIn("train_configured_transunet_r50_cuda", specs)
        self.assertIn("infer_official_synapse", specs)
        self.assertIn("train_step_official_synapse", specs)
        self.assertIn("check_cuda", specs)
        self.assertIn("infer_official_synapse_cuda", specs)
        self.assertIn("train_step_official_synapse_cuda", specs)
        self.assertIn("train_quick_official_synapse_cuda", specs)
        self.assertIn("train_stage_official_synapse_cuda", specs)
        self.assertIn("train_full_official_synapse_cuda", specs)
        self.assertIn("eval_final_official_synapse_cuda", specs)
        self.assertIn("eval_configured_vnet_baseline_cuda", specs)
        self.assertIn("eval_configured_transunet_eca_cuda", specs)
        self.assertIn("smoke_model_forward.py", " ".join(specs["infer_official_synapse"].command))
        self.assertIn("smoke_train_step.py", " ".join(specs["train_step_official_synapse"].command))
        self.assertIn("check_cuda.py", " ".join(specs["check_cuda"].command))
        self.assertIn("--device cuda", " ".join(specs["infer_official_synapse_cuda"].command))
        self.assertIn("--device cuda", " ".join(specs["train_step_official_synapse_cuda"].command))
        quick_train = " ".join(specs["train_quick_official_synapse_cuda"].command)
        self.assertIn("train.py", quick_train)
        self.assertIn("--device cuda", quick_train)
        self.assertIn("--max_train_steps 2", quick_train)
        self.assertIn("--snapshot_path", quick_train)
        stage_train = " ".join(specs["train_stage_official_synapse_cuda"].command)
        self.assertIn("train.py", stage_train)
        self.assertIn("--device cuda", stage_train)
        self.assertIn("--max_train_steps 1000", stage_train)
        self.assertIn("--checkpoint_interval 1", stage_train)
        self.assertIn("--progress_interval 10", stage_train)
        self.assertIn("official_synapse_cuda_stage", stage_train)
        self.assertTrue(specs["train_stage_official_synapse_cuda"].background)
        full_train = " ".join(specs["train_full_official_synapse_cuda"].command)
        self.assertIn("train.py", full_train)
        self.assertIn("--device cuda", full_train)
        self.assertIn("--max_epochs 50", full_train)
        self.assertIn("--checkpoint_interval 10", full_train)
        self.assertIn("--progress_interval 10", full_train)
        self.assertIn("official_synapse_cuda_full", full_train)
        self.assertNotIn("--max_train_steps", full_train)
        self.assertTrue(specs["train_full_official_synapse_cuda"].background)
        final_eval = " ".join(specs["eval_final_official_synapse_cuda"].command)
        self.assertIn("test.py", final_eval)
        self.assertIn("--snapshot_path", final_eval)
        self.assertIn("official_synapse_cuda_full", final_eval)
        self.assertIn("--metrics_output", final_eval)
        self.assertIn("final_validation_metrics.json", final_eval)
        self.assertTrue(specs["eval_final_official_synapse_cuda"].background)

        completed = Mock(returncode=0, stdout='{"status":"ok"}\n', stderr="")
        with patch("vit_medseg_lab.server.subprocess.run", return_value=completed) as subprocess_run:
            result = run_job("inspect_official_synapse")

        self.assertTrue(result["ok"])
        self.assertEqual(result["job"], "inspect_official_synapse")
        self.assertIn("stdout", result)
        subprocess_run.assert_called_once()

    def test_configured_training_spec_defaults_to_vnet_baseline_1000_slices_50_epochs(self):
        spec = build_configured_training_spec(
            "train_configured_vnet_baseline_cuda",
            {"model": "vnet_baseline", "run_mode": "dry_run"},
        )
        command = " ".join(spec.command)

        self.assertIn("train_vnet_baseline.py", command)
        self.assertIn("--train-slice-limit 1000", command)
        self.assertIn("--max-epochs 50", command)
        self.assertIn("--device cuda", command)
        self.assertIn("--dry-run", command)
        self.assertIn("vnet_baseline_official_synapse_configured", command)
        self.assertFalse(spec.background)

    def test_configured_training_spec_allows_thesis_transunet_variants(self):
        spec = build_configured_training_spec(
            "train_configured_transunet_eca_cuda",
            {
                "model": "transunet_eca",
                "run_mode": "dry_run",
                "train_slice_limit": "1000",
                "max_epochs": "50",
            },
        )
        command = " ".join(spec.command)

        self.assertIn("train.py", command)
        self.assertIn("--model_variant transunet_eca", command)
        self.assertIn("--train_slice_limit 1000", command)
        self.assertIn("--max_epochs 50", command)
        self.assertIn("--dry_run", command)
        self.assertIn("transunet_eca_official_synapse_configured", command)
        self.assertFalse(spec.background)

    def test_configured_training_spec_allows_attention_skip_focal_variant(self):
        spec = build_configured_training_spec(
            "train_configured_transunet_attention_skip_focal_cuda",
            {"model": "transunet_attention_skip_focal", "run_mode": "start"},
        )
        command = " ".join(spec.command)

        self.assertIn("--model_variant transunet_attention_skip_focal", command)
        self.assertIn("transunet_attention_skip_focal_official_synapse_configured", command)
        self.assertTrue(spec.background)

    def test_configured_evaluation_spec_builds_eca_archive_job(self):
        spec = build_configured_evaluation_spec(
            "eval_configured_vnet_baseline_cuda",
            {"model": "transunet_eca", "device": "cuda", "run_mode": "evaluate"},
        )
        command = " ".join(spec.command)

        self.assertEqual(spec.key, "eval_configured_transunet_eca_cuda")
        self.assertTrue(spec.background)
        self.assertIn("ECA-TransUNet_R50", spec.label)
        self.assertIn("-m vit_medseg_lab.evaluation_jobs", command)
        self.assertIn("--model transunet_eca", command)
        self.assertIn("--device cuda", command)
        self.assertEqual(spec.log_dir.name, "transunet_eca_official_synapse_configured")

    def test_evaluation_job_entry_supports_dry_run(self):
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "vit_medseg_lab.evaluation_jobs",
                "--dry-run",
                "--model",
                "transunet_eca",
                "--device",
                "cpu",
            ],
            cwd=Path(__file__).resolve().parents[1],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )

        self.assertIn("model: transunet_eca", result.stdout)
        self.assertIn("snapshot_path:", result.stdout)
        self.assertIn("metrics_output:", result.stdout)

    def test_configured_training_spec_allows_transunet_overrides(self):
        spec = build_configured_training_spec(
            "train_configured_transunet_r50_cuda",
            {
                "model": "transunet_r50",
                "run_mode": "start",
                "train_slice_limit": "800",
                "max_epochs": "10",
                "batch_size": "2",
                "device": "cpu",
            },
        )
        command = " ".join(spec.command)

        self.assertIn("train.py", command)
        self.assertIn("--train_slice_limit 800", command)
        self.assertIn("--max_epochs 10", command)
        self.assertIn("--batch_size 2", command)
        self.assertIn("--device cpu", command)
        self.assertNotIn("--dry_run", command)
        self.assertTrue(spec.background)

    def test_configured_training_dry_run_uses_subprocess_run(self):
        completed = Mock(returncode=0, stdout="Dry run complete\n", stderr="")
        with patch("vit_medseg_lab.server.subprocess.run", return_value=completed) as subprocess_run:
            result = run_job(
                "train_configured_vnet_baseline_cuda",
                {"model": "vnet_baseline", "run_mode": "dry_run"},
            )

        self.assertTrue(result["ok"])
        self.assertEqual(result["job"], "train_configured_vnet_baseline_cuda")
        self.assertIn("--dry-run", " ".join(result["command"]))
        subprocess_run.assert_called_once()

    def test_background_training_job_returns_pid_and_log_paths(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            spec = JobSpec(
                key="train_full_official_synapse_cuda",
                label="CUDA 正式训练",
                description="background train",
                command=[sys.executable, "-c", "print('train')"],
                cwd=temp_path,
                background=True,
                log_dir=temp_path / "run",
            )
            process = Mock(pid=12345)
            run_dir = temp_path / "run"
            run_dir.mkdir()
            (run_dir / "stdout.log").write_text("old stdout\n", encoding="utf-8")
            (run_dir / "stderr.log").write_text("old RuntimeError\n", encoding="utf-8")

            with patch("vit_medseg_lab.server.build_job_specs", return_value={spec.key: spec}), \
                patch("vit_medseg_lab.server.subprocess.Popen", return_value=process) as popen:
                result = run_job(spec.key)

            self.assertTrue(result["ok"])
            self.assertTrue(result["background"])
            self.assertEqual(result["pid"], 12345)
            self.assertIn("stdout.log", result["stdout_log"])
            self.assertIn("stderr.log", result["stderr_log"])
            self.assertIn("pid.txt", result["pid_file"])
            self.assertNotIn("old stdout", (run_dir / "stdout.log").read_text(encoding="utf-8"))
            self.assertNotIn("old RuntimeError", (run_dir / "stderr.log").read_text(encoding="utf-8"))
            popen.assert_called_once()

    def test_background_training_job_blocks_parallel_cuda_training(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            full_dir = temp_path / "full"
            full_dir.mkdir()
            (full_dir / "pid.txt").write_text("12345", encoding="utf-8")
            full_spec = JobSpec(
                key="train_full_official_synapse_cuda",
                label="CUDA 全量长训（慎用）",
                description="background train",
                command=[sys.executable, "-c", "print('full')"],
                cwd=temp_path,
                background=True,
                log_dir=full_dir,
            )
            stage_spec = JobSpec(
                key="train_stage_official_synapse_cuda",
                label="CUDA 阶段训练",
                description="stage train",
                command=[sys.executable, "-c", "print('stage')"],
                cwd=temp_path,
                background=True,
                log_dir=temp_path / "stage",
            )

            with patch("vit_medseg_lab.server.build_job_specs", return_value={full_spec.key: full_spec, stage_spec.key: stage_spec}), \
                patch("vit_medseg_lab.server._is_process_running", return_value=True), \
                patch("vit_medseg_lab.server.subprocess.Popen") as popen:
                result = run_job(stage_spec.key)

            self.assertFalse(result["ok"])
            self.assertTrue(result["blocked_by_running_job"])
            self.assertEqual(result["blocking_job"], full_spec.key)
            self.assertEqual(result["blocking_pid"], 12345)
            self.assertEqual(result["monitor_job"], full_spec.key)
            self.assertIn("未启动新的训练进程", result["error"])
            popen.assert_not_called()

    def test_background_training_status_reports_logs_and_checkpoints(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            run_dir = temp_path / "run"
            run_dir.mkdir()
            (run_dir / "pid.txt").write_text("12345", encoding="utf-8")
            (run_dir / "stdout.log").write_text("iteration 1 : loss : 1.0\niteration 2 : loss : 0.9\n", encoding="utf-8")
            (run_dir / "stderr.log").write_text("0%| progress\nTraceback: real error\n", encoding="utf-8")
            (run_dir / "progress.jsonl").write_text(
                '{"event":"iteration","iteration":1,"max_iterations":50,"loss":1.0,"loss_ce":0.8,"loss_dice":1.2,"lr":0.001}\n'
                '{"event":"iteration","iteration":2,"max_iterations":50,"loss":0.9,"loss_ce":0.7,"loss_dice":1.1,"lr":0.0009}\n',
                encoding="utf-8",
            )
            checkpoint = run_dir / "epoch_9.pth"
            checkpoint.write_bytes(b"checkpoint")
            spec = JobSpec(
                key="train_full_official_synapse_cuda",
                label="CUDA 正式训练",
                description="background train",
                command=[sys.executable, "-c", "print('train')"],
                cwd=temp_path,
                background=True,
                log_dir=run_dir,
            )

            with patch("vit_medseg_lab.server.build_job_specs", return_value={spec.key: spec}), \
                patch("vit_medseg_lab.server._is_process_running", return_value=True):
                status = get_job_status(spec.key)

            self.assertTrue(status["ok"])
            self.assertTrue(status["running"])
            self.assertEqual(status["pid"], 12345)
            self.assertIn("iteration 2", status["stdout_tail"])
            self.assertNotIn("progress", status["stderr_tail"])
            self.assertIn("real error", status["stderr_tail"])
            self.assertEqual(status["progress"]["latest"]["iteration"], 2)
            self.assertEqual(status["progress"]["latest"]["loss"], 0.9)
            self.assertEqual(status["checkpoints"][0]["name"], "epoch_9.pth")

    def test_legacy_training_log_estimates_progress_and_remaining_time(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            run_dir = temp_path / "run"
            run_dir.mkdir()
            (run_dir / "pid.txt").write_text("12345", encoding="utf-8")
            (run_dir / "stdout.log").write_text("", encoding="utf-8")
            (run_dir / "stderr.log").write_text("", encoding="utf-8")
            (run_dir / "log.txt").write_text(
                "[09:00:00.000] Namespace(max_epochs=50, batch_size=1)\n"
                "[09:00:00.100] 10 iterations per epoch. 100 max iterations \n"
                "[09:00:01.000] iteration 1 : loss : 1.0, loss_ce: 0.9\n"
                "[09:01:00.000] iteration 20 : loss : 0.5, loss_ce: 0.4\n",
                encoding="utf-8",
            )
            spec = JobSpec(
                key="train_full_official_synapse_cuda",
                label="CUDA formal training",
                description="background train",
                command=[sys.executable, "-c", "print('train')"],
                cwd=temp_path,
                background=True,
                log_dir=run_dir,
            )

            with patch("vit_medseg_lab.server.build_job_specs", return_value={spec.key: spec}), \
                patch("vit_medseg_lab.server._is_process_running", return_value=True):
                status = get_job_status(spec.key)

        progress = status["progress"]
        self.assertEqual(progress["latest"]["iteration"], 20)
        self.assertEqual(progress["max_iterations"], 100)
        self.assertEqual(progress["progress_percent"], 20.0)
        self.assertEqual(progress["latest"]["max_iterations"], 100)
        self.assertAlmostEqual(progress["elapsed_seconds"], 59.0, places=1)
        self.assertGreater(progress["iterations_per_second"], 0)
        self.assertGreater(progress["eta_seconds"], 200)
        self.assertLess(progress["eta_seconds"], 300)

    def test_gpu_status_parses_nvidia_smi_output(self):
        gpu_result = Mock(
            returncode=0,
            stdout="0, NVIDIA RTX 3060, 41, 5220, 12288, 58, 96.5, 170.0\n",
            stderr="",
        )
        process_result = Mock(
            returncode=0,
            stdout="12345, python.exe, 4200\n",
            stderr="",
        )

        with patch("vit_medseg_lab.server.subprocess.run", side_effect=[gpu_result, process_result]):
            status = get_gpu_status()

        self.assertTrue(status["available"])
        self.assertEqual(status["gpus"][0]["utilization_percent"], 41.0)
        self.assertEqual(status["gpus"][0]["memory_used_mib"], 5220.0)
        self.assertEqual(status["processes"][0]["pid"], 12345)

    def test_training_monitor_combines_job_progress_and_gpu_state(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            run_dir = temp_path / "run"
            run_dir.mkdir()
            (run_dir / "pid.txt").write_text("12345", encoding="utf-8")
            (run_dir / "progress.jsonl").write_text(
                '{"event":"iteration","iteration":4,"max_iterations":20,"loss":0.55,"loss_ce":0.4,"loss_dice":0.7,"lr":0.0005}\n',
                encoding="utf-8",
            )
            spec = JobSpec(
                key="train_full_official_synapse_cuda",
                label="CUDA formal training",
                description="background train",
                command=[sys.executable, "-c", "print('train')"],
                cwd=temp_path,
                background=True,
                log_dir=run_dir,
            )

            with patch("vit_medseg_lab.server.build_job_specs", return_value={spec.key: spec}), \
                patch("vit_medseg_lab.server._is_process_running", return_value=True), \
                patch(
                    "vit_medseg_lab.server.get_gpu_status",
                    return_value={
                        "available": True,
                        "gpus": [{"index": 0, "utilization_percent": 60.0, "memory_used_mib": 5000.0, "memory_total_mib": 8192.0}],
                        "processes": [],
                    },
                ):
                monitor = get_training_monitor(spec.key)

        self.assertTrue(monitor["ok"])
        self.assertTrue(monitor["running"])
        self.assertTrue(monitor["gpu"]["available"])
        self.assertEqual(monitor["progress"]["latest"]["iteration"], 4)
        self.assertEqual(monitor["progress"]["progress_percent"], 20.0)

    def test_cli_validation_log_batch_compare_and_summary(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            masks = root / "masks"
            pred_root = root / "predictions"
            model = pred_root / "model_a"
            out = root / "out"
            masks.mkdir()
            model.mkdir(parents=True)
            out.mkdir()
            (masks / "case_001.txt").write_text("1 1\n0 1\n", encoding="utf-8")
            (model / "case_001.txt").write_text("1 1\n0 1\n", encoding="utf-8")

            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "vit_medseg_lab.cli",
                    "validate",
                    "--predictions",
                    str(model),
                    "--masks",
                    str(masks),
                    "--output",
                    str(out / "validation.txt"),
                ],
                check=True,
            )
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "vit_medseg_lab.cli",
                    "batch-evaluate",
                    "--predictions-root",
                    str(pred_root),
                    "--masks",
                    str(masks),
                    "--output-dir",
                    str(out),
                    "--summary",
                    str(out / "batch.csv"),
                ],
                check=True,
            )
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "vit_medseg_lab.cli",
                    "compare",
                    "--metrics",
                    str(out / "model_a_metrics.csv"),
                    "--output",
                    str(out / "compare.csv"),
                ],
                check=True,
            )
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "vit_medseg_lab.cli",
                    "log",
                    "--log-file",
                    str(out / "runs.jsonl"),
                    "--run-id",
                    "run-001",
                    "--project-name",
                    "MedSeg",
                    "--model-name",
                    "model_a",
                    "--dataset-name",
                    "Demo",
                    "--metrics-path",
                    str(out / "model_a_metrics.csv"),
                ],
                check=True,
            )
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "vit_medseg_lab.cli",
                    "export-summary",
                    "--project-name",
                    "MedSeg",
                    "--log-file",
                    str(out / "runs.jsonl"),
                    "--comparison",
                    str(out / "model_a_metrics.csv"),
                    "--output",
                    str(out / "summary.json"),
                ],
                check=True,
            )
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "vit_medseg_lab.cli",
                    "dashboard",
                    "--output",
                    str(out / "dashboard.html"),
                    "--comparison",
                    str(out / "compare.csv"),
                    "--batch-summary",
                    str(out / "batch.csv"),
                    "--log-file",
                    str(out / "runs.jsonl"),
                    "--validation",
                    str(out / "validation.txt"),
                    "--summary",
                    str(out / "summary.json"),
                ],
                check=True,
            )

            with (out / "compare.csv").open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            dashboard = (out / "dashboard.html").read_text(encoding="utf-8")

            self.assertEqual(rows[0]["model"], "model_a")
            self.assertEqual(summary["run_summary"]["completed"], 1)
            self.assertIn("MedSeg Lab", dashboard)

    def test_cli_demo_builds_complete_operation_workspace(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / "demo_workspace"

            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "vit_medseg_lab.cli",
                    "demo",
                    "--output-dir",
                    str(output_dir),
                ],
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True,
            )

            expected_files = [
                "config.json",
                "manifest.json",
                "split.json",
                "validation.txt",
                "batch_summary.csv",
                "comparison.csv",
                "project_summary.json",
                "report.md",
                "dashboard.html",
                "操作指南.md",
            ]
            missing = [name for name in expected_files if not (output_dir / name).exists()]
            self.assertEqual(missing, [])
            self.assertIn("Demo workspace ready", result.stdout)
            self.assertIn("dashboard.html", result.stdout)

            dashboard = (output_dir / "dashboard.html").read_text(encoding="utf-8")
            guide = (output_dir / "操作指南.md").read_text(encoding="utf-8")
            self.assertIn("操作流程", dashboard)
            self.assertIn("医学图像分割实验管理与评估软件", guide)
            self.assertIn("python -m vit_medseg_lab.cli demo", guide)

    def test_material_check_writes_submission_evidence(self):
        from vit_medseg_lab.material_audit import write_material_check

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source_dir = root / "src"
            source_dir.mkdir()
            (source_dir / "main.py").write_text("print('a')\nprint('b')\n", encoding="utf-8")
            (source_dir / "helper.py").write_text("VALUE = 1\n", encoding="utf-8")
            manual = root / "manual.docx"
            source_doc = root / "source.docx"
            screenshot_dir = root / "screenshots"
            screenshot_dir.mkdir()
            manual.write_bytes(b"manual")
            source_doc.write_bytes(b"source")
            (screenshot_dir / "full-browser.png").write_bytes(b"image")

            result = write_material_check(
                output_dir=root / "check",
                source_root=source_dir,
                manual_path=manual,
                source_doc_path=source_doc,
                screenshot_dir=screenshot_dir,
            )

            payload = json.loads(result.json_path.read_text(encoding="utf-8"))
            markdown = result.markdown_path.read_text(encoding="utf-8")
            with result.source_manifest_path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))

            self.assertEqual(payload["source_summary"]["python_files"], 2)
            self.assertEqual(payload["source_summary"]["total_lines"], 3)
            self.assertEqual(payload["status"], "needs_review")
            self.assertIn("源程序行数不足 3000 行", markdown)
            self.assertEqual(rows[0]["path"], "helper.py")
            self.assertEqual(rows[1]["line_count"], "2")

    def test_cli_material_check_exports_material_check_files(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source_dir = root / "src"
            screenshot_dir = root / "screenshots"
            output_dir = root / "out"
            source_dir.mkdir()
            screenshot_dir.mkdir()
            (source_dir / "app.py").write_text("print('ok')\n", encoding="utf-8")
            (root / "manual.docx").write_bytes(b"manual")
            (root / "source.docx").write_bytes(b"source")
            (screenshot_dir / "dashboard.png").write_bytes(b"image")

            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "vit_medseg_lab.cli",
                    "material-check",
                    "--source-root",
                    str(source_dir),
                    "--manual",
                    str(root / "manual.docx"),
                    "--source-doc",
                    str(root / "source.docx"),
                    "--screenshots",
                    str(screenshot_dir),
                    "--output-dir",
                    str(output_dir),
                ],
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True,
            )

            self.assertIn("Wrote material check", result.stdout)
            self.assertTrue((output_dir / "material_check.json").exists())
            self.assertTrue((output_dir / "material_check.md").exists())
            self.assertTrue((output_dir / "source_manifest.csv").exists())


if __name__ == "__main__":
    unittest.main()
