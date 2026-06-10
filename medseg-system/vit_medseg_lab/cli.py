from __future__ import annotations

import argparse
import json
from pathlib import Path

from .batch import batch_evaluate, write_batch_summary
from .compare import compare_metric_files, write_comparison_csv
from .config import ExperimentConfig
from .dashboard import build_dashboard_from_files, write_dashboard
from .dataset import build_manifest, split_cases, write_manifest
from .demo import build_demo_workspace
from .evaluation import evaluate_predictions, write_metrics_csv
from .experiment_log import ExperimentRun, append_run, load_runs
from .exporters import build_project_summary, write_json_summary
from .reports import load_metrics_csv, render_markdown_report, write_markdown_report
from .server import serve_dashboard
from .material_audit import write_material_check
from .validators import has_errors, issues_to_text, validate_case_directories


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MATERIALS_ROOT = PROJECT_ROOT.parent / "soft-copyright-materials"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vit-medseg-lab",
        description="Medical image segmentation experiment management and evaluation toolkit.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    init_parser = subparsers.add_parser("init", help="Create an experiment config file.")
    init_parser.add_argument("--output", required=True, help="Config JSON output path.")
    init_parser.add_argument("--project-name", default="Medical Segmentation Experiment")
    init_parser.add_argument("--version", default="V1.0")
    init_parser.add_argument("--seed", type=int, default=2026)
    init_parser.add_argument("--model-name", default="ECA-TransUNet_R50")
    init_parser.set_defaults(func=_cmd_init)

    manifest_parser = subparsers.add_parser("manifest", help="Build an image-mask case manifest.")
    manifest_parser.add_argument("--images", required=True, help="Image directory.")
    manifest_parser.add_argument("--masks", required=True, help="Mask directory.")
    manifest_parser.add_argument("--output", required=True, help="Manifest JSON output path.")
    manifest_parser.add_argument("--split-output", help="Optional split JSON output path.")
    manifest_parser.add_argument("--train-ratio", type=float, default=0.8)
    manifest_parser.add_argument("--seed", type=int, default=2026)
    manifest_parser.set_defaults(func=_cmd_manifest)

    evaluate_parser = subparsers.add_parser("evaluate", help="Evaluate prediction masks.")
    evaluate_parser.add_argument("--predictions", required=True, help="Prediction mask directory.")
    evaluate_parser.add_argument("--masks", required=True, help="Ground-truth mask directory.")
    evaluate_parser.add_argument("--output", required=True, help="Metrics CSV output path.")
    evaluate_parser.set_defaults(func=_cmd_evaluate)

    report_parser = subparsers.add_parser("report", help="Render a Markdown metrics report.")
    report_parser.add_argument("--metrics", required=True, help="Metrics CSV path.")
    report_parser.add_argument("--output", required=True, help="Markdown report output path.")
    report_parser.add_argument("--title", default="Segmentation Evaluation Report")
    report_parser.add_argument("--model", default="ECA-TransUNet_R50")
    report_parser.add_argument("--dataset", default="Custom Dataset")
    report_parser.set_defaults(func=_cmd_report)

    validate_parser = subparsers.add_parser("validate", help="Validate prediction and mask directories.")
    validate_parser.add_argument("--predictions", required=True, help="Prediction mask directory.")
    validate_parser.add_argument("--masks", required=True, help="Ground-truth mask directory.")
    validate_parser.add_argument("--output", help="Optional validation report path.")
    validate_parser.set_defaults(func=_cmd_validate)

    log_parser = subparsers.add_parser("log", help="Append an experiment run to a JSONL log.")
    log_parser.add_argument("--log-file", required=True, help="Experiment log JSONL path.")
    log_parser.add_argument("--run-id", required=True)
    log_parser.add_argument("--project-name", required=True)
    log_parser.add_argument("--model-name", required=True)
    log_parser.add_argument("--dataset-name", required=True)
    log_parser.add_argument("--status", default="completed")
    log_parser.add_argument("--metrics-path", default="")
    log_parser.add_argument("--report-path", default="")
    log_parser.add_argument("--notes", default="")
    log_parser.set_defaults(func=_cmd_log)

    batch_parser = subparsers.add_parser("batch-evaluate", help="Evaluate multiple model prediction directories.")
    batch_parser.add_argument("--predictions-root", required=True, help="Directory containing one subdirectory per model.")
    batch_parser.add_argument("--masks", required=True, help="Ground-truth mask directory.")
    batch_parser.add_argument("--output-dir", required=True, help="Directory for per-model metrics CSV files.")
    batch_parser.add_argument("--summary", required=True, help="Batch summary CSV path.")
    batch_parser.set_defaults(func=_cmd_batch_evaluate)

    compare_parser = subparsers.add_parser("compare", help="Rank model metrics CSV files.")
    compare_parser.add_argument("--metrics", nargs="+", required=True, help="One or more metrics CSV files.")
    compare_parser.add_argument("--output", required=True, help="Comparison CSV output path.")
    compare_parser.add_argument("--sort-by", choices=["dice", "iou", "hd95"], default="dice")
    compare_parser.set_defaults(func=_cmd_compare)

    summary_parser = subparsers.add_parser("export-summary", help="Export a JSON project summary.")
    summary_parser.add_argument("--project-name", required=True)
    summary_parser.add_argument("--log-file", required=True)
    summary_parser.add_argument("--comparison", nargs="*", default=[])
    summary_parser.add_argument("--output", required=True)
    summary_parser.set_defaults(func=_cmd_export_summary)

    dashboard_parser = subparsers.add_parser("dashboard", help="Generate a local HTML dashboard.")
    dashboard_parser.add_argument("--output", required=True, help="Dashboard HTML output path.")
    dashboard_parser.add_argument("--title", default="医学图像分割实验管理与评估软件 V1.0")
    dashboard_parser.add_argument("--comparison", help="Comparison CSV path.")
    dashboard_parser.add_argument("--batch-summary", help="Batch summary CSV path.")
    dashboard_parser.add_argument("--log-file", help="Experiment log JSONL path.")
    dashboard_parser.add_argument("--validation", help="Validation report path.")
    dashboard_parser.add_argument("--report", help="Markdown report path.")
    dashboard_parser.add_argument("--summary", help="Project summary JSON path.")
    dashboard_parser.set_defaults(func=_cmd_dashboard)

    demo_parser = subparsers.add_parser("demo", help="Create a complete guided demo workspace.")
    demo_parser.add_argument("--output-dir", required=True, help="Directory for generated demo files.")
    demo_parser.set_defaults(func=_cmd_demo)

    serve_parser = subparsers.add_parser("serve", help="Serve the dashboard with local execution APIs.")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8765)
    serve_parser.add_argument("--directory", default="work", help="Directory containing dashboard.html.")
    serve_parser.set_defaults(func=_cmd_serve)

    material_parser = subparsers.add_parser("material-check", help="Export a local project material checklist.")
    material_parser.add_argument("--source-root", default=str(PROJECT_ROOT / "vit_medseg_lab"))
    material_parser.add_argument(
        "--manual",
        default=str(DEFAULT_MATERIALS_ROOT / "医学图像分割实验管理与评估软件V1.0_使用说明书.docx"),
    )
    material_parser.add_argument(
        "--source-doc",
        default=str(DEFAULT_MATERIALS_ROOT / "医学图像分割实验管理与评估软件V1.0_源程序.docx"),
    )
    material_parser.add_argument("--screenshots", default=str(DEFAULT_MATERIALS_ROOT / "screenshots"))
    material_parser.add_argument("--output-dir", default="work/material-check")
    material_parser.set_defaults(func=_cmd_material_check)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)
    return 0


def _cmd_init(args: argparse.Namespace) -> None:
    config = ExperimentConfig(
        project_name=args.project_name,
        version=args.version,
        seed=args.seed,
        model_name=args.model_name,
    )
    config.to_json(args.output)
    print(f"Wrote config: {args.output}")


def _cmd_manifest(args: argparse.Namespace) -> None:
    records = build_manifest(args.images, args.masks)
    write_manifest(records, args.output)
    print(f"Wrote manifest with {len(records)} cases: {args.output}")

    if args.split_output:
        split = split_cases(records, train_ratio=args.train_ratio, seed=args.seed)
        target = Path(args.split_output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(split, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote split: {args.split_output}")


def _cmd_evaluate(args: argparse.Namespace) -> None:
    rows = evaluate_predictions(args.predictions, args.masks)
    write_metrics_csv(rows, args.output)
    print(f"Wrote metrics for {max(len(rows) - 1, 0)} cases: {args.output}")


def _cmd_report(args: argparse.Namespace) -> None:
    metrics = load_metrics_csv(args.metrics)
    content = render_markdown_report(
        title=args.title,
        summary={"model": args.model, "dataset": args.dataset},
        metrics=metrics,
    )
    write_markdown_report(content, args.output)
    print(f"Wrote report: {args.output}")


def _cmd_validate(args: argparse.Namespace) -> None:
    issues = validate_case_directories(args.predictions, args.masks)
    content = issues_to_text(issues)
    if args.output:
        target = Path(args.output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        print(f"Wrote validation report: {args.output}")
    else:
        print(content, end="")
    if has_errors(issues):
        raise SystemExit(2)


def _cmd_log(args: argparse.Namespace) -> None:
    run = ExperimentRun(
        run_id=args.run_id,
        project_name=args.project_name,
        model_name=args.model_name,
        dataset_name=args.dataset_name,
        status=args.status,
        metrics_path=args.metrics_path,
        report_path=args.report_path,
        notes=args.notes,
    )
    append_run(args.log_file, run)
    print(f"Appended run {args.run_id}: {args.log_file}")


def _cmd_batch_evaluate(args: argparse.Namespace) -> None:
    rows = batch_evaluate(args.predictions_root, args.masks, args.output_dir)
    write_batch_summary(rows, args.summary)
    print(f"Wrote batch summary for {len(rows)} models: {args.summary}")


def _cmd_compare(args: argparse.Namespace) -> None:
    rows = compare_metric_files(args.metrics, sort_by=args.sort_by)
    write_comparison_csv(rows, args.output)
    print(f"Wrote comparison for {len(rows)} models: {args.output}")


def _cmd_export_summary(args: argparse.Namespace) -> None:
    runs = load_runs(args.log_file)
    comparison = compare_metric_files(args.comparison) if args.comparison else []
    summary = build_project_summary(args.project_name, runs, comparison)
    write_json_summary(summary, args.output)
    print(f"Wrote project summary: {args.output}")


def _cmd_dashboard(args: argparse.Namespace) -> None:
    content = build_dashboard_from_files(
        title=args.title,
        comparison_path=args.comparison,
        batch_summary_path=args.batch_summary,
        runs_path=args.log_file,
        validation_path=args.validation,
        report_path=args.report,
        summary_path=args.summary,
    )
    write_dashboard(content, args.output)
    print(f"Wrote dashboard: {args.output}")


def _cmd_demo(args: argparse.Namespace) -> None:
    paths = build_demo_workspace(args.output_dir)
    print(f"Demo workspace ready: {args.output_dir}")
    print(f"Dashboard: {paths['dashboard']}")
    print(f"Operation guide: {paths['guide']}")


def _cmd_serve(args: argparse.Namespace) -> None:
    serve_dashboard(args.host, args.port, Path(args.directory).resolve())


def _cmd_material_check(args: argparse.Namespace) -> None:
    result = write_material_check(
        output_dir=args.output_dir,
        source_root=args.source_root,
        manual_path=args.manual,
        source_doc_path=args.source_doc,
        screenshot_dir=args.screenshots,
    )
    print(f"Wrote material check: {result.markdown_path}")


if __name__ == "__main__":
    raise SystemExit(main())
