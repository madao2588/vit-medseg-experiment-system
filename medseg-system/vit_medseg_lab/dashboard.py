from __future__ import annotations

import csv
import html
import json
from pathlib import Path
from typing import Iterable

from .experiment_log import ExperimentRun, load_runs
from .training_artifacts import TrainingArtifact, discover_training_artifacts


WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
TRAINING_RUNS_ROOT = WORKSPACE_ROOT / "work" / "training_runs"


DEFAULT_DATA_SOURCES = [
    {
        "dataset": "MyDataset",
        "role": "公开训练数据",
        "source": "Synapse Multi-Atlas Labeling Beyond the Cranial Vault",
        "records": "83 例有标签训练图像、83 例标签、72 例无标签测试图像",
        "status": "已确认 Synapse 实体清单；真实文件下载需账号和数据条款",
        "links": [
            "syn10285054 averaged-training-images",
            "syn10285076 averaged-training-labels",
            "syn10284975 averaged-testing-images",
        ],
    },
    {
        "dataset": "MSD Task02 Heart",
        "role": "公开评估数据",
        "source": "Medical Segmentation Decathlon Task02 Heart",
        "records": "20 例有效训练病例、10 例公开测试病例",
        "status": "公开 tar 归档已下载、解压、真实转换并通过数据检查",
        "links": [
            "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task02_Heart.tar",
            "SHA256 4277dc6dfe100142aa8060e895f6ff0f81c5b733703ea250bd294df8f820bcba",
            "prepared train_slices 1087, validation_volumes 4",
        ],
    },
    {
        "dataset": "R50+ViT-B_16",
        "role": "预训练权重",
        "source": "Google Storage vit_models / ImageNet21k",
        "records": "R50+ViT-B_16.npz，461217452 字节",
        "status": "已下载到 work/models，并通过模型前向检查；训练环境支持 CUDA 任务",
        "links": [
            "https://storage.googleapis.com/vit_models/imagenet21k/R50%2BViT-B_16.npz",
            "SHA256 ff009bf39bb4f9198b834cfe46aba2bfdaf730e933ab3e3c4b1edf4226eaafbe",
            "torch 2.12.0+cu126, Python 3.12.13, CUDA ready",
        ],
    },
    {
        "dataset": "Synapse/BTCV 预处理数据",
        "role": "训练验证数据",
        "source": "公开预处理数据包",
        "records": "2211 个训练 npz、12 个验证 h5、9 类分割标签",
        "status": "已下载到 work/datasets/TransUNetDrive/prepared，并通过数据检查和前向检查",
        "links": [
            "公开预处理数据源",
            "project_TransUNet.zip 983123674 bytes",
            "用于训练任务、验证评估和指标归档",
        ],
    },
]


def build_dashboard_from_files(
    title: str,
    comparison_path: str | Path | None = None,
    batch_summary_path: str | Path | None = None,
    runs_path: str | Path | None = None,
    validation_path: str | Path | None = None,
    report_path: str | Path | None = None,
    summary_path: str | Path | None = None,
) -> str:
    comparison = _read_csv(comparison_path) if comparison_path else []
    batch_summary = _read_csv(batch_summary_path) if batch_summary_path else []
    runs = load_runs(runs_path) if runs_path else []
    validation_text = _read_text(validation_path) if validation_path else ""
    report_text = _read_text(report_path) if report_path else ""
    summary = _read_json(summary_path) if summary_path else {}
    training_artifacts = discover_training_artifacts(TRAINING_RUNS_ROOT)
    return render_dashboard(
        title=title,
        comparison=comparison,
        batch_summary=batch_summary,
        runs=runs,
        validation_text=validation_text,
        report_text=report_text,
        summary=summary,
        training_artifacts=training_artifacts,
    )


def _clean_summary(summary: dict[str, object]) -> dict[str, object]:
    cleaned = dict(summary)
    if _contains_corrupt_text(cleaned.get("project_name")):
        cleaned["project_name"] = "医学图像分割实验管理与评估软件"

    sources = cleaned.get("data_sources")
    if not isinstance(sources, list) or not sources or _contains_corrupt_text(sources):
        cleaned["data_sources"] = DEFAULT_DATA_SOURCES
    return cleaned


def _contains_corrupt_text(value: object) -> bool:
    if isinstance(value, str):
        return "???" in value or "\ufffd" in value
    if isinstance(value, dict):
        return any(_contains_corrupt_text(item) for item in value.values())
    if isinstance(value, list):
        return any(_contains_corrupt_text(item) for item in value)
    return False


def render_dashboard(
    title: str,
    comparison: list[dict[str, str]],
    batch_summary: list[dict[str, str]],
    runs: list[ExperimentRun],
    validation_text: str = "",
    report_text: str = "",
    summary: dict[str, object] | None = None,
    training_artifacts: list[TrainingArtifact] | None = None,
) -> str:
    summary = _clean_summary(summary or {})
    training_artifacts = training_artifacts or []
    report_body = _report_text_with_training_artifacts(report_text, summary, training_artifacts)
    model_count = len(comparison) or len(batch_summary)
    run_count = len(runs)
    validation_state = "通过" if "no issues" in validation_text.lower() or "passed" in validation_text.lower() else "待检查"

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(title)}</title>
  <style>
{_css()}
  </style>
</head>
<body>
  <aside class="sidebar">
    <div class="brand">
      <div class="brand-mark">M</div>
      <div>
        <strong>MedSeg Lab</strong>
        <span>V1.0</span>
      </div>
    </div>
    <nav class="page-nav" aria-label="主页面">
      <a href="#overview" data-page-link="overview">概览</a>
      <a href="#tools" data-page-link="tools">操作台</a>
      <a href="#data" data-page-link="data">数据管理</a>
      <a href="#execution" data-page-link="execution">模型训练</a>
      <a href="#ranking" data-page-link="ranking">模型排行</a>
      <a href="#runs" data-page-link="runs">实验记录</a>
      <a href="#report" data-page-link="report">报告归档</a>
    </nav>
  </aside>
  <main class="app">
    <header class="topbar">
      <div>
        <h1>{html.escape(title)}</h1>
        <p>医学图像分割实验管理、评估、对比与报告导出</p>
      </div>
      <div class="status">本地离线运行</div>
    </header>

    <div class="page-shell">
      <section id="page-overview" class="page" data-page="overview" data-page-label="概览">
        <div class="metric-grid">
          {_metric_card("训练监控", "等待刷新", "来自模型训练任务", "overview-real-training-status")}
          {_metric_card("训练进度", "等待刷新", "按迭代日志更新", "overview-real-training-progress")}
          {_metric_card("权重文件", "等待刷新", "训练过程保存的模型权重", "overview-real-checkpoints")}
          {_metric_card("评估状态", "已完成", "已生成 Dice/IoU/HD95", "overview-real-eval-status")}
        </div>

        {_overview_status_panel(summary)}

        <section id="workflow-panel" class="panel">
          <div class="panel-title">
            <h2>操作流程</h2>
            <p>从数据准备、模型训练到评估报告的完整工作流。</p>
          </div>
          <div class="workflow-grid">
            {_step_card("1", "准备数据", "放入图像、标注和模型预测结果，保持病例文件名一致。")}
            {_step_card("2", "启动训练", "配置模型、数据集、设备和训练参数，执行预检后启动训练。")}
            {_step_card("3", "结果评估", "计算 Dice、IoU、HD95，并生成每个模型的指标 CSV。")}
            {_step_card("4", "对比归档", "输出模型排行、实验报告、运行记录和本地仪表盘。")}
          </div>
        </section>
      </section>

      {_operation_panel(comparison)}

      {_data_source_panel(summary)}

      {_execution_panel(runs, comparison)}

      <section id="page-ranking" class="page panel" data-page="ranking" data-page-label="模型排行">
        <div class="panel-title">
          <h2>模型排行</h2>
          <p>综合展示 Dice、IoU、HD95 指标，便于选择实验结果。</p>
        </div>
        {_ranking_summary_grid(comparison)}
        {_ranking_evaluation_panel()}
        <div class="ranking-toolbar" role="group" aria-label="模型排行操作">
          <label class="filter-field" for="model-filter">
            <span>筛选模型</span>
            <input id="model-filter" type="search" placeholder="输入模型名称" autocomplete="off">
          </label>
          <label class="filter-field metric-filter" for="dice-threshold">
            <span>Dice 不低于</span>
            <input id="dice-threshold" type="number" min="0" max="1" step="0.001" placeholder="例如 0.85">
          </label>
          <label class="filter-field metric-filter" for="hd95-threshold">
            <span>HD95 不高于</span>
            <input id="hd95-threshold" type="number" min="0" step="0.1" placeholder="例如 10">
          </label>
          <div class="sort-group" aria-label="排序指标">
            <span>排序</span>
            <button type="button" data-sort="dice" class="active" title="按 Dice 从高到低排序">Dice</button>
            <button type="button" data-sort="iou" title="按 IoU 从高到低排序">IoU</button>
            <button type="button" data-sort="hd95" title="按 HD95 从低到高排序">HD95</button>
          </div>
          <span id="ranking-count" class="result-count">{model_count} 个模型</span>
        </div>
        <div id="ranking-detail" class="detail-panel compact-detail" aria-live="polite">
          <div class="detail-kicker">模型详情</div>
          <h3>点击表格行查看指标</h3>
          <p>可按 Dice、IoU、HD95 排序，也可以用阈值筛掉不想看的模型。</p>
          <button type="button" id="copy-selected-ranking" disabled>复制选中指标</button>
        </div>
        {_ranking_table(comparison)}
      </section>

      <section id="page-runs" class="page" data-page="runs" data-page-label="实验记录">
        <div class="two-column fill-page">
          <div id="runs-log" class="panel">
            <div class="panel-title">
              <h2>实验日志</h2>
              <p>记录模型、数据集、指标文件和报告文件。</p>
            </div>
            {_run_health_grid(runs, validation_state)}
            <div class="section-toolbar run-toolbar">
              <label class="filter-field" for="run-filter">
                <span>筛选运行</span>
                <input id="run-filter" type="search" placeholder="输入 run id、模型或数据集" autocomplete="off">
              </label>
              <label class="filter-field compact-filter" for="run-status-filter">
                <span>状态</span>
                <select id="run-status-filter">
                  <option value="">全部</option>
                  <option value="completed">completed</option>
                  <option value="running">running</option>
                  <option value="failed">failed</option>
                </select>
              </label>
              <span id="run-count" class="result-count">{len(runs)} 条记录</span>
            </div>
            {_runs_table(runs)}
          </div>
          <div id="quality-panel" class="panel">
            <div class="panel-title">
              <h2>数据校验</h2>
              <p>当前状态：{html.escape(validation_state)}</p>
            </div>
            <div id="run-detail" class="detail-panel compact-detail" aria-live="polite">
              <div class="detail-kicker">运行详情</div>
              <h3>请选择一条运行记录</h3>
              <p>点击左侧表格行后，这里会显示运行编号、模型、数据集和状态。</p>
            </div>
            <pre>{html.escape(validation_text or "未提供校验文件")}</pre>
          </div>
        </div>
      </section>

      <section id="page-report" class="page panel" data-page="report" data-page-label="报告归档">
        <div class="panel-title">
          <h2>报告归档</h2>
          <p>由评估结果自动生成，用于实验过程留存和结果复核。</p>
        </div>
        {_report_assets_panel(summary)}
        {_training_artifacts_panel(training_artifacts)}
        <div class="section-toolbar report-toolbar">
          <label class="filter-field" for="report-search">
            <span>报告内搜索</span>
            <input id="report-search" type="search" placeholder="输入 Dice、模型名、路径等关键词" autocomplete="off">
          </label>
          <div class="toolbar-actions">
            <button type="button" id="copy-report">复制报告</button>
          </div>
          <span id="report-match-count" class="result-count">等待搜索</span>
        </div>
        <pre id="report-body">{html.escape(report_body)}</pre>
      </section>

      <nav class="page-controls" aria-label="分页操作">
        <button type="button" id="page-prev" title="上一页">上一页</button>
        <div>
          <strong id="page-indicator">概览</strong>
          <div id="page-dots" class="page-dots" aria-label="页面指示器"></div>
        </div>
        <button type="button" id="page-next" title="下一页">下一页</button>
      </nav>
      </div>
  </main>
  <script>
{_script()}
  </script>
</body>
</html>
"""


def write_dashboard(content: str, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")


def _read_csv(path: str | Path | None) -> list[dict[str, str]]:
    if not path:
        return []
    source = Path(path)
    if not source.exists():
        return []
    with source.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _read_text(path: str | Path | None) -> str:
    if not path:
        return ""
    source = Path(path)
    return source.read_text(encoding="utf-8") if source.exists() else ""


def _read_json(path: str | Path | None) -> dict[str, object]:
    if not path:
        return {}
    source = Path(path)
    return json.loads(source.read_text(encoding="utf-8")) if source.exists() else {}


def _metric_card(label: str, value: str, help_text: str, value_id: str | None = None) -> str:
    id_attr = f' id="{html.escape(value_id, quote=True)}"' if value_id else ""
    return f"""
      <article class="metric-card">
        <span>{html.escape(label)}</span>
        <strong{id_attr}>{html.escape(value)}</strong>
        <small>{html.escape(help_text)}</small>
      </article>
    """


def _step_card(number: str, title: str, body: str) -> str:
    return f"""
      <article class="step-card">
        <span>{html.escape(number)}</span>
        <div>
          <strong>{html.escape(title)}</strong>
          <p>{html.escape(body)}</p>
        </div>
      </article>
    """


def _status_card(label: str, value: str, detail: str, element_id: str | None = None) -> str:
    id_attr = f' id="{html.escape(element_id, quote=True)}"' if element_id else ""
    return f"""
      <article class="status-card">
        <span>{html.escape(label)}</span>
        <strong{id_attr}>{html.escape(value)}</strong>
        <small>{html.escape(detail)}</small>
      </article>
    """


def _overview_status_panel(summary: dict[str, object]) -> str:
    data_sources = summary.get("data_sources", [])
    data_count = len(data_sources) if isinstance(data_sources, list) else 0
    return f"""
        <section id="overview-status-panel" class="panel compact-panel">
          <div class="panel-title">
            <h2>当前状态</h2>
            <p>集中查看训练、数据、评估和报告输出状态。</p>
          </div>
          <div class="status-grid">
            {_status_card("训练进度", "等待刷新", "来自模型训练监控", "overview-training-progress")}
            {_status_card("预计剩余", "-", "按实时迭代速度估算", "overview-training-eta")}
            {_status_card("数据资源", str(data_count), "已整理到数据管理页")}
            {_status_card("报告资产", "4 项", "配置、指标、日志、仪表盘")}
          </div>
        </section>
    """


def _tool_process_panel() -> str:
    steps = [
        ("01", "配置项目", "确认项目名称、模型名称、随机种子和输出目录。"),
        ("02", "检查数据", "检查图像、标注、预测结果和训练数据目录。"),
        ("03", "执行训练", "从模型训练页启动训练并观察反馈。"),
        ("04", "归档报告", "导出指标表、模型排行、运行日志和实验报告。"),
    ]
    items = "\n".join(
        f"""
        <article class="pipeline-step">
          <span>{html.escape(number)}</span>
          <strong>{html.escape(title)}</strong>
          <small>{html.escape(body)}</small>
        </article>
        """
        for number, title, body in steps
    )
    return f"""
      <section id="tool-process-panel" class="process-panel">
        <div class="pipeline-strip">
          {items}
        </div>
      </section>
    """


def _data_readiness_board(sources: list[dict[str, object]]) -> str:
    if not sources:
        return '<section id="data-readiness-board" class="readiness-board"><div class="empty compact">暂无数据来源</div></section>'

    cards = []
    for source in sources:
        dataset = str(source.get("dataset", "-"))
        role = str(source.get("role", "-"))
        status = str(source.get("status", "-"))
        cards.append(
            f"""
            <article class="status-card readiness-card">
              <span>{html.escape(role)}</span>
              <strong>{html.escape(dataset)}</strong>
              <small>{html.escape(status)}</small>
            </article>
            """
        )
    return f"""
      <section id="data-readiness-board" class="readiness-board">
        <div class="block-title">
          <strong>数据就绪情况</strong>
          <span>{len(cards)} 项来源</span>
        </div>
        <div class="readiness-grid">
          {''.join(cards)}
        </div>
      </section>
    """


def _metric_as_float(row: dict[str, str], key: str) -> float | None:
    try:
        return float(row.get(key, ""))
    except (TypeError, ValueError):
        return None


def _format_metric(value: float | None) -> str:
    return "-" if value is None else f"{value:.6f}"


def _ranking_summary_grid(comparison: list[dict[str, str]]) -> str:
    if not comparison:
        return '<section id="ranking-summary-grid" class="summary-grid"><div class="empty compact">暂无模型指标</div></section>'

    return f"""
        <section id="ranking-summary-grid" class="summary-grid">
          {_status_card("真实评估", "已完成", "来自最终模型验证输出")}
          {_status_card("当前表格", str(len(comparison)), "真实验证记录")}
          {_status_card("输出要求", "Dice / IoU / HD95", "来自真实验证集预测结果")}
          {_status_card("下一步", "优化模型", "可继续调参、扩训或补充对比模型")}
        </section>
    """


def _run_health_grid(runs: list[ExperimentRun], validation_state: str) -> str:
    completed = sum(1 for run in runs if run.status.lower() == "completed")
    latest = runs[-1].run_id if runs else "-"
    return f"""
            <section id="run-health-grid" class="health-grid">
              {_status_card("运行记录", str(len(runs)), "已写入 runs.jsonl")}
              {_status_card("完成记录", str(completed), "状态为 completed")}
              {_status_card("最新 Run", latest, "最近一次实验编号")}
              {_status_card("校验状态", validation_state, "预测与标注一致性")}
            </section>
    """


def _report_assets_panel(summary: dict[str, object]) -> str:
    project_name = str(summary.get("project_name") or "医学图像分割实验管理与评估软件")
    assets = [
        ("项目配置", "config.json"),
        ("模型指标", "metrics/*.csv"),
        ("运行日志", "runs.jsonl"),
        ("可视化仪表盘", "dashboard.html"),
    ]
    items = "\n".join(
        f"""
        <article class="material-item">
          <strong>{html.escape(label)}</strong>
          <span>{html.escape(path)}</span>
          <button type="button" data-copy-text="{html.escape(path, quote=True)}">复制路径</button>
        </article>
        """
        for label, path in assets
    )
    return f"""
        <section id="report-assets-panel" class="report-materials">
          <div class="block-title">
            <strong>报告资产</strong>
            <span>{html.escape(project_name)}</span>
          </div>
          <div class="report-material-grid">
            {items}
          </div>
        </section>
    """


def _training_artifacts_panel(training_artifacts: list[TrainingArtifact]) -> str:
    if not training_artifacts:
        rows = '<tr><td colspan="7">暂无训练产物</td></tr>'
    else:
        rows = "".join(
            f"""
            <tr>
              <td>{html.escape(artifact.model_name)}</td>
              <td>{html.escape(_training_status_label(artifact.status))}</td>
              <td>{artifact.epochs or "-"}</td>
              <td>{artifact.iterations or "-"}</td>
              <td>{html.escape(artifact.latest_loss or "-")}</td>
              <td>{artifact.checkpoint_count}</td>
              <td>{html.escape(Path(artifact.latest_checkpoint).name if artifact.latest_checkpoint else "-")}</td>
            </tr>
            """
            for artifact in training_artifacts
        )
    return f"""
        <section id="training-artifacts-panel" class="report-materials training-artifacts">
          <div class="block-title">
            <strong>训练产物归档</strong>
            <span>{len(training_artifacts)} 条训练记录</span>
          </div>
          <div class="table-wrap">
            <table id="training-artifacts-table">
              <thead>
                <tr><th>模型</th><th>状态</th><th>Epoch</th><th>Iteration</th><th>最新 loss</th><th>权重数量</th><th>最新权重</th></tr>
              </thead>
              <tbody>{rows}</tbody>
            </table>
          </div>
        </section>
    """


def _report_text_with_training_artifacts(
    report_text: str,
    summary: dict[str, object],
    training_artifacts: list[TrainingArtifact],
) -> str:
    base = report_text if report_text and not _contains_corrupt_text(report_text) else json.dumps(summary, ensure_ascii=False, indent=2)
    if not training_artifacts:
        return base
    lines = [
        "## 训练产物归档",
        "",
        "| model | status | epoch | iteration | latest_loss | checkpoints | latest_checkpoint |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for artifact in training_artifacts:
        lines.append(
            "| {model} | {status} | {epochs} | {iterations} | {loss} | {checkpoints} | {checkpoint} |".format(
                model=artifact.model_name,
                status=_training_status_label(artifact.status),
                epochs=artifact.epochs or "",
                iterations=artifact.iterations or "",
                loss=artifact.latest_loss or "",
                checkpoints=artifact.checkpoint_count,
                checkpoint=Path(artifact.latest_checkpoint).name if artifact.latest_checkpoint else "",
            )
        )
    return base.rstrip() + "\n\n" + "\n".join(lines) + "\n"


def _training_status_label(status: str) -> str:
    labels = {
        "training_completed_pending_eval": "训练完成，待验证评估",
        "training_artifact": "训练产物",
        "evaluated": "已评估",
    }
    return labels.get(status, status or "-")


def _operation_panel(comparison: list[dict[str, str]]) -> str:
    return f"""
    <section id="page-tools" class="page panel" data-page="tools" data-page-label="操作台">
      <div class="panel-title">
        <h2>操作台</h2>
        <p>常用命令可复制，模型对比 CSV 可直接预览。</p>
      </div>
      {_tool_process_panel()}
      <div class="tool-grid">
        <div id="command-panel" class="tool-block">
          <div class="block-title">
            <strong>命令清单</strong>
            <span id="tool-message" aria-live="polite">等待操作</span>
          </div>
          <div class="command-list">
            {_command_row("一键演示", "python -m vit_medseg_lab.cli demo --output-dir work/demo")}
            {_command_row("数据校验", "python -m vit_medseg_lab.cli validate --predictions examples/predictions --masks examples/masks --output work/validation.txt")}
            {_command_row("批量评估", "python -m vit_medseg_lab.cli batch-evaluate --predictions-root work/multi_predictions --masks examples/masks --output-dir work/metrics --summary work/batch_summary.csv")}
            {_command_row("模型对比", "python -m vit_medseg_lab.cli compare --metrics work/metrics/eca_transunet_metrics.csv work/metrics/baseline_unet_metrics.csv --output work/comparison.csv")}
            {_command_row("生成仪表盘", "python -m vit_medseg_lab.cli dashboard --output work/dashboard.html --comparison work/comparison.csv --batch-summary work/batch_summary.csv --log-file work/runs.jsonl --validation work/validation.txt --report work/report.md --summary work/project_summary.json")}
          </div>
        </div>
        <div class="tool-block">
          <div class="block-title">
            <strong>CSV 预览</strong>
            <span>支持 comparison.csv 内容</span>
          </div>
          <textarea id="csv-input" spellcheck="false">{html.escape(_comparison_csv_text(comparison))}</textarea>
          <div class="tool-actions">
            <button type="button" id="preview-csv">预览 CSV</button>
            <button type="button" id="clear-csv">清空</button>
          </div>
          <div id="preview-table" class="preview-table" aria-live="polite">
            <div class="empty compact">粘贴 CSV 后点击预览</div>
          </div>
        </div>
      </div>
    </section>
    """


def _data_source_panel(summary: dict[str, object]) -> str:
    sources = _data_sources_from_summary(summary)
    cards = "\n".join(_data_source_card(source) for source in sources)
    return f"""
    <section id="page-data" class="page panel" data-page="data" data-page-label="数据管理">
      <div class="panel-title">
        <h2>数据资源管理</h2>
        <p>管理训练数据、评估数据、预训练权重和数据检查命令。</p>
      </div>
      {_data_readiness_board(sources)}
      <div class="section-toolbar data-toolbar">
        <label class="filter-field" for="data-source-filter">
          <span>筛选来源</span>
          <input id="data-source-filter" type="search" placeholder="输入数据集、模型、权重等关键词" autocomplete="off">
        </label>
        <label class="filter-field compact-filter" for="data-status-filter">
          <span>状态</span>
          <select id="data-status-filter">
            <option value="">全部</option>
            <option value="已">已就绪/已整理</option>
            <option value="待">待处理</option>
          </select>
        </label>
        <div class="toolbar-actions">
          <button type="button" data-run-job="inspect_official_synapse">检查训练数据</button>
          <button type="button" data-navigate="execution">进入训练</button>
        </div>
      </div>
      <div class="data-workspace">
        <div>
          <div class="block-title">
            <strong>来源清单</strong>
            <span id="data-source-count">{len(sources)} 项</span>
          </div>
          <div class="source-grid">
            {cards}
          </div>
        </div>
        <aside id="data-source-detail" class="detail-panel" aria-live="polite">
          <div class="detail-kicker">当前选中</div>
          <h3>请选择一个数据来源</h3>
          <p>点击左侧来源卡片后，这里会显示路径、状态、链接和下一步动作。</p>
        </aside>
      </div>
      <div class="section-toolbar command-toolbar">
        <label class="filter-field" for="data-command-filter">
          <span>筛选命令</span>
          <input id="data-command-filter" type="search" placeholder="输入检查、训练、评估等关键词" autocomplete="off">
        </label>
        <span id="data-command-count" class="result-count">等待筛选</span>
      </div>
      <div class="source-commands">
        {_command_row("生成公开数据清单", "cd ../vit-transunet-experiment-rebuild && python scripts/fetch_synapse_manifest.py --output data_sources/synapse_mydataset_manifest.json --commands-output data_sources/download_mydataset_synapse.ps1")}
        {_command_row("检查公开评估数据", "cd ../vit-transunet-experiment-rebuild && python scripts/download_msd_heart.py --check-only")}
        {_command_row("检查训练数据", "python outputs/vit-transunet-experiment-rebuild/scripts/inspect_dataset.py --root work/datasets/TransUNetDrive/prepared --list-dir work/datasets/TransUNetDrive/prepared/lists --json")}
        {_command_row("下载预训练权重", "cd ../vit-transunet-experiment-rebuild && python scripts/download_pretrained_vit.py --output ../../work/models/vit_checkpoint/imagenet21k/R50+ViT-B_16.npz")}
        {_command_row("检查训练环境", "python outputs/vit-transunet-experiment-rebuild/scripts/check_cuda.py --json")}
        {_command_row("训练前前向检查", "python outputs/vit-transunet-experiment-rebuild/scripts/smoke_model_forward.py --dataset-root work/datasets/TransUNetDrive/prepared --list-dir work/datasets/TransUNetDrive/prepared/lists --model-path work/models/vit_checkpoint/imagenet21k/R50+ViT-B_16.npz --num-classes 9 --device cpu --json")}
        {_command_row("快速训练", "cd outputs/vit-transunet-experiment-rebuild && python train.py --dataset OfficialSynapse --root_path ../../work/datasets/TransUNetDrive/prepared --list_dir ../../work/datasets/TransUNetDrive/prepared/lists --pretrained_path ../../work/models/vit_checkpoint/imagenet21k/R50+ViT-B_16.npz --num_classes 9 --device cuda --max_epochs 1 --max_train_steps 2 --progress_interval 1 --batch_size 1 --num_workers 0 --snapshot_path ../../work/training_runs/official_synapse_cuda_quick")}
        {_command_row("阶段训练", "cd outputs/vit-transunet-experiment-rebuild && python train.py --dataset OfficialSynapse --root_path ../../work/datasets/TransUNetDrive/prepared --list_dir ../../work/datasets/TransUNetDrive/prepared/lists --pretrained_path ../../work/models/vit_checkpoint/imagenet21k/R50+ViT-B_16.npz --num_classes 9 --device cuda --max_epochs 50 --max_train_steps 1000 --checkpoint_interval 1 --progress_interval 10 --batch_size 1 --num_workers 0 --snapshot_path ../../work/training_runs/official_synapse_cuda_stage")}
        {_command_row("完整训练", "cd outputs/vit-transunet-experiment-rebuild && python train.py --dataset OfficialSynapse --root_path ../../work/datasets/TransUNetDrive/prepared --list_dir ../../work/datasets/TransUNetDrive/prepared/lists --pretrained_path ../../work/models/vit_checkpoint/imagenet21k/R50+ViT-B_16.npz --num_classes 9 --device cuda --max_epochs 50 --checkpoint_interval 10 --progress_interval 10 --batch_size 1 --num_workers 0 --snapshot_path ../../work/training_runs/official_synapse_cuda_full")}
        {_command_row("最终模型评估", "cd outputs/vit-transunet-experiment-rebuild && python test.py --dataset OfficialSynapse --volume_path ../../work/datasets/TransUNetDrive/prepared --list_dir ../../work/datasets/TransUNetDrive/prepared/lists --num_classes 9 --max_epochs 50 --batch_size 1 --base_lr 0.001 --seed 2026 --snapshot_path ../../work/training_runs/official_synapse_cuda_full --metrics_output ../../work/evaluation_runs/official_synapse_cuda_full/final_validation_metrics.json")}
        {_command_row("模型前向检查", "python outputs/vit-transunet-experiment-rebuild/scripts/smoke_model_forward.py --dataset-root work/datasets/MSD_Heart/prepared --list-dir work/datasets/MSD_Heart/prepared/lists --model-path work/models/vit_checkpoint/imagenet21k/R50+ViT-B_16.npz --device cpu --json")}
      </div>
    </section>
    """


def _execution_panel(runs: list[ExperimentRun], comparison: list[dict[str, str]]) -> str:
    return f"""
    <section id="page-execution" class="page panel" data-page="execution" data-page-label="模型训练">
      <div class="panel-title">
        <h2>模型训练管理</h2>
        <p class="compat-label">训练任务控制台</p>
        <p>统一配置模型、数据集、设备和训练参数。先执行“生成命令/预检”核对环境，再按需启动后台训练。</p>
      </div>
      <div class="execution-layout execution-monitor-grid">
        <div class="execution-panel">
          <div class="block-title">
            <strong>训练配置</strong>
            <span id="job-state" aria-live="polite">等待任务</span>
          </div>
          <form id="training-config-form" class="training-form">
            <div class="form-grid">
              <label class="form-field">
                <span>模型</span>
                <select id="training-model" name="model">
                  <option value="vnet_baseline" selected>V-Net baseline</option>
                  <option value="transunet_r50">TransUNet_R50</option>
                  <option value="transunet_se">SE-TransUNet_R50</option>
                  <option value="transunet_eca">ECA-TransUNet_R50</option>
                  <option value="transunet_attention_skip">Attention Skip</option>
                  <option value="transunet_attention_skip_focal">Attention Skip + Focal Loss</option>
                </select>
              </label>
              <label class="form-field">
                <span>数据集</span>
                <select id="training-dataset" name="dataset">
                  <option value="official_synapse" selected>Synapse/BTCV 训练验证数据</option>
                </select>
              </label>
              <label class="form-field">
                <span>训练切片上限</span>
                <input id="train-slice-limit" name="train_slice_limit" type="number" min="1" max="100000" step="1" value="1000">
              </label>
              <label class="form-field">
                <span>Epoch</span>
                <input id="max-epochs" name="max_epochs" type="number" min="1" max="300" step="1" value="50">
              </label>
              <label class="form-field">
                <span>Batch size</span>
                <input id="batch-size" name="batch_size" type="number" min="1" max="32" step="1" value="1">
              </label>
              <label class="form-field">
                <span>设备</span>
                <select id="training-device" name="device">
                  <option value="cuda" selected>CUDA</option>
                  <option value="cpu">CPU</option>
                </select>
              </label>
              <label class="form-field">
                <span>学习率</span>
                <input id="base-lr" name="base_lr" type="number" min="0.000001" max="1" step="0.0001" value="0.001">
              </label>
              <label class="form-field">
                <span>随机种子</span>
                <input id="training-seed" name="seed" type="number" min="0" max="999999" step="1" value="2026">
              </label>
              <label class="form-field">
                <span>保存间隔</span>
                <input id="checkpoint-interval" name="checkpoint_interval" type="number" min="1" max="100" step="1" value="1">
              </label>
              <label class="form-field">
                <span>反馈间隔</span>
                <input id="progress-interval" name="progress_interval" type="number" min="1" max="1000" step="1" value="10">
              </label>
            </div>
            <div id="training-model-note" class="execution-summary">当前准备运行 V-Net baseline：1000 个训练切片，50 epochs。</div>
            <div class="run-actions">
              <button type="button" class="run-button configured-run-button configured-train-button" data-run-job="train_configured_vnet_baseline_cuda" data-run-mode="dry_run">
                <strong>生成命令/预检</strong>
                <span>不启动训练，只验证参数和路径</span>
              </button>
              <button type="button" class="run-button configured-run-button configured-train-button primary-run" data-run-job="train_configured_vnet_baseline_cuda" data-run-mode="start">
                <strong>开始后台训练</strong>
                <span>按当前参数启动真实训练</span>
              </button>
              <button type="button" id="evaluate-current-model" class="run-button configured-run-button configured-eval-button" data-run-job="eval_configured_vnet_baseline_cuda" data-run-mode="evaluate">
                <strong>评估并归档</strong>
                <span>评估当前模型最新权重，刷新排行和报告</span>
              </button>
            </div>
          </form>
          <p class="run-hint">建议先运行预检确认命令、数据和训练环境，之后再启动后台训练。</p>
          <pre id="job-output" class="job-output">训练命令、启动结果和执行反馈会显示在这里。</pre>
        </div>
        <section class="monitor-panel training-feedback">
          <div class="block-title">
            <strong>训练状态</strong>
            <span id="training-feedback-state" aria-live="polite">等待刷新</span>
          </div>
          <div class="feedback-actions">
            <label class="inline-control" for="monitor-job-select">
              <span>监控对象</span>
              <select id="monitor-job-select">
                <option value="train_configured_vnet_baseline_cuda">V-Net baseline</option>
                <option value="train_configured_transunet_r50_cuda">TransUNet_R50</option>
                <option value="train_configured_transunet_se_cuda">SE-TransUNet_R50</option>
                <option value="train_configured_transunet_eca_cuda">ECA-TransUNet_R50</option>
                <option value="train_configured_transunet_attention_skip_cuda">Attention Skip</option>
                <option value="train_configured_transunet_attention_skip_focal_cuda">Attention Skip + Focal Loss</option>
                <option value="eval_configured_vnet_baseline_cuda">V-Net baseline 评估</option>
                <option value="eval_configured_transunet_r50_cuda">TransUNet_R50 评估</option>
                <option value="eval_configured_transunet_se_cuda">SE-TransUNet_R50 评估</option>
                <option value="eval_configured_transunet_eca_cuda">ECA-TransUNet_R50 评估</option>
                <option value="eval_configured_transunet_attention_skip_cuda">Attention Skip 评估</option>
                <option value="eval_configured_transunet_attention_skip_focal_cuda">Attention Skip + Focal Loss 评估</option>
                <option value="train_stage_official_synapse_cuda">阶段训练任务</option>
                <option value="train_full_official_synapse_cuda">完整训练任务</option>
                <option value="train_quick_official_synapse_cuda">快速训练任务</option>
              </select>
            </label>
            <button type="button" id="refresh-training-status">刷新监控</button>
            <label class="toggle-control">
              <input id="monitor-auto-refresh" type="checkbox" checked>
              <span>自动刷新</span>
            </label>
          </div>
          <div class="monitor-card-grid">
            <div class="monitor-card"><span>运行状态</span><strong id="monitor-running-value">未运行</strong></div>
            <div class="monitor-card"><span>PID</span><strong id="monitor-pid-value">-</strong></div>
            <div class="monitor-card"><span>刷新时间</span><strong id="monitor-updated-value">-</strong></div>
            <div class="monitor-card"><span>迭代进度</span><strong id="monitor-iteration-value">-</strong></div>
            <div class="monitor-card"><span>最新 loss</span><strong id="monitor-loss-value">-</strong></div>
            <div class="monitor-card"><span>完成比例</span><strong id="monitor-progress-value">-</strong></div>
            <div class="monitor-card"><span>预计剩余</span><strong id="monitor-eta-value">-</strong></div>
            <div class="monitor-card"><span>训练速度</span><strong id="monitor-speed-value">-</strong></div>
            <div class="monitor-card"><span>已用时</span><strong id="monitor-elapsed-value">-</strong></div>
          </div>
          <div class="progress-track" aria-label="训练进度">
            <div id="training-progress-bar" class="progress-fill"></div>
          </div>
          <div id="training-progress-label" class="progress-label">等待训练进度</div>
        </section>
        <section id="gpu-monitor-panel" class="monitor-panel">
          <div class="block-title">
            <strong>GPU 资源</strong>
            <span id="gpu-updated-value">未刷新</span>
          </div>
          <div class="monitor-card-grid">
            <div class="monitor-card"><span>GPU 占用</span><strong id="gpu-utilization-value">-</strong></div>
            <div class="monitor-card"><span>显存</span><strong id="gpu-memory-value">-</strong></div>
            <div class="monitor-card"><span>温度</span><strong id="gpu-temperature-value">-</strong></div>
            <div class="monitor-card"><span>功耗</span><strong id="gpu-power-value">-</strong></div>
          </div>
          <div id="gpu-processes-value" class="process-list">等待 GPU 数据</div>
        </section>
        <section id="training-effect-panel" class="monitor-panel chart-panel">
          <div class="block-title">
            <strong>训练效果</strong>
            <span>loss 曲线</span>
          </div>
          <canvas id="loss-chart" width="720" height="260" aria-label="Loss curve"></canvas>
          <div id="loss-chart-legend" class="chart-legend">total loss / CE / Dice</div>
        </section>
        <section id="checkpoint-panel" class="monitor-panel">
          <div class="block-title">
            <strong>权重文件</strong>
            <span id="checkpoint-count-value">0 个</span>
          </div>
          <div id="checkpoint-list" class="checkpoint-list">暂无权重文件</div>
        </section>
        {_execution_metrics_panel(comparison)}
        <section id="execution-run-history-panel" class="monitor-panel execution-run-history">
          <div class="block-title">
            <strong>已执行记录</strong>
            <span id="execution-run-count">{len(runs)} 条正式记录</span>
          </div>
          <div class="section-toolbar execution-run-toolbar">
            <label class="filter-field" for="execution-run-filter">
              <span>筛选记录</span>
              <input id="execution-run-filter" type="search" placeholder="输入 run id、模型或数据集" autocomplete="off">
            </label>
            <label class="filter-field compact-filter" for="execution-run-status-filter">
              <span>状态</span>
              <select id="execution-run-status-filter">
                <option value="">全部</option>
                <option value="completed">completed</option>
                <option value="running">running</option>
                <option value="failed">failed</option>
                <option value="pending">pending</option>
              </select>
            </label>
          </div>
          {_execution_runs_table(runs)}
          <div id="execution-run-detail" class="detail-panel compact-detail" aria-live="polite">
            <div class="detail-kicker">运行详情</div>
            <h3>请选择一条记录</h3>
            <p>这里会显示 runs.jsonl 中已归档的模型、数据集、状态、指标路径和报告路径。</p>
          </div>
        </section>
        <section id="execution-history-panel" class="monitor-panel execution-history">
          <div class="block-title">
            <strong>网页执行历史</strong>
            <span id="execution-history-count">0 条</span>
          </div>
          <div id="execution-history-list" class="execution-history-list"></div>
          <div id="execution-history-empty" class="empty compact">还没有通过网页按钮执行过任务</div>
          <div id="execution-history-detail" class="detail-panel compact-detail" aria-live="polite">
            <div class="detail-kicker">执行详情</div>
            <h3>等待任务</h3>
            <p>预检、环境检查和后台训练启动结果会保存在这里。</p>
          </div>
        </section>
        <section class="monitor-panel log-panel">
          <div class="block-title">
            <strong>干净日志</strong>
            <span>隐藏 tqdm 进度条</span>
          </div>
          <pre id="training-status-output" class="job-output">训练状态、错误日志和权重文件会显示在这里。</pre>
        </section>
      </div>
    </section>
    """

def _data_sources_from_summary(summary: dict[str, object]) -> list[dict[str, object]]:
    sources = summary.get("data_sources") if isinstance(summary, dict) else None
    if isinstance(sources, list) and sources:
        return [source for source in sources if isinstance(source, dict)]
    return DEFAULT_DATA_SOURCES


def _data_source_card(source: dict[str, object]) -> str:
    links = source.get("links", [])
    if not isinstance(links, list):
        links = [str(links)]
    link_items = "".join(f"<li>{html.escape(str(link))}</li>" for link in links)
    role = str(source.get("role", "数据集"))
    dataset = str(source.get("dataset", "-"))
    source_text = str(source.get("source", ""))
    records = str(source.get("records", ""))
    status = str(source.get("status", ""))
    links_text = " | ".join(str(link) for link in links)
    search_text = " ".join([role, dataset, source_text, records, status, links_text]).lower()
    return f"""
      <article class="source-card" role="button" tabindex="0"
        data-source-card="true"
        data-role="{html.escape(role, quote=True)}"
        data-dataset="{html.escape(dataset, quote=True)}"
        data-source="{html.escape(source_text, quote=True)}"
        data-records="{html.escape(records, quote=True)}"
        data-status="{html.escape(status, quote=True)}"
        data-links="{html.escape(links_text, quote=True)}"
        data-search-text="{html.escape(search_text, quote=True)}">
        <div>
          <span>{html.escape(role)}</span>
          <strong>{html.escape(dataset)}</strong>
        </div>
        <p>{html.escape(source_text)}</p>
        <dl>
          <div><dt>规模</dt><dd>{html.escape(records)}</dd></div>
          <div><dt>状态</dt><dd>{html.escape(status)}</dd></div>
        </dl>
        <ul>{link_items}</ul>
      </article>
    """


def _command_row(label: str, command: str) -> str:
    command_attr = html.escape(command, quote=True)
    search_text = f"{label} {command}".lower()
    return f"""
            <div class="command-row" data-command-row="true" data-search-text="{html.escape(search_text, quote=True)}">
              <div>
                <strong>{html.escape(label)}</strong>
                <code>{html.escape(command)}</code>
              </div>
              <button type="button" data-copy-command="{command_attr}" title="复制命令">复制</button>
            </div>
    """


def _run_job_button(label: str, job: str, help_text: str) -> str:
    return f"""
      <button type="button" class="run-button" data-run-job="{html.escape(job, quote=True)}">
        <strong>{html.escape(label)}</strong>
        <span>{html.escape(help_text)}</span>
      </button>
    """


def _execution_metrics_panel(comparison: list[dict[str, str]]) -> str:
    latest = comparison[0] if comparison else {}
    model = latest.get("model", "等待评估结果")
    dice = latest.get("dice", "-")
    iou = latest.get("iou", "-")
    hd95 = latest.get("hd95", "-")
    metrics_path = latest.get("metrics_path", "")
    return f"""
        <section id="execution-metrics-panel" class="monitor-panel execution-metrics-panel"
          data-model="{html.escape(model, quote=True)}"
          data-dice="{html.escape(dice, quote=True)}"
          data-iou="{html.escape(iou, quote=True)}"
          data-hd95="{html.escape(hd95, quote=True)}"
          data-metrics-path="{html.escape(metrics_path, quote=True)}">
          <div class="block-title">
            <strong>最终验证指标</strong>
            <span id="execution-metrics-model">{html.escape(model)}</span>
          </div>
          <div class="monitor-card-grid">
            <div class="monitor-card"><span>Dice</span><strong id="execution-dice-value">{html.escape(dice)}</strong></div>
            <div class="monitor-card"><span>IoU</span><strong id="execution-iou-value">{html.escape(iou)}</strong></div>
            <div class="monitor-card"><span>HD95</span><strong id="execution-hd95-value">{html.escape(hd95)}</strong></div>
            <div class="monitor-card"><span>指标文件</span><strong id="execution-metrics-path">{html.escape(metrics_path or "-")}</strong></div>
          </div>
        </section>
    """


def _comparison_csv_text(rows: Iterable[dict[str, str]]) -> str:
    columns = ["rank", "model", "dice", "iou", "hd95"]
    lines = [",".join(columns)]
    for row in rows:
        lines.append(",".join(row.get(column, "") for column in columns))
    return "\n".join(lines)


def _ranking_evaluation_panel() -> str:
    return """
        <section id="ranking-eval-panel" class="detail-panel ranking-eval-panel compact-detail">
          <div class="detail-kicker">真实评估</div>
          <div class="ranking-eval-grid">
            <label class="form-field" for="ranking-eval-model">
              <span>待评估模型</span>
              <select id="ranking-eval-model">
                <option value="vnet_baseline">V-Net baseline</option>
                <option value="transunet_r50">TransUNet_R50</option>
                <option value="transunet_se">SE-TransUNet_R50</option>
                <option value="transunet_eca" selected>ECA-TransUNet_R50</option>
                <option value="transunet_attention_skip">Attention Skip TransUNet_R50</option>
                <option value="transunet_attention_skip_focal">Attention Skip + Focal Loss TransUNet_R50</option>
              </select>
            </label>
            <label class="form-field" for="ranking-eval-device">
              <span>设备</span>
              <select id="ranking-eval-device">
                <option value="cuda" selected>CUDA</option>
                <option value="cpu">CPU</option>
              </select>
            </label>
            <button type="button" id="ranking-evaluate-model" class="run-button ranking-eval-button" data-run-job="eval_configured_transunet_eca_cuda" data-run-mode="evaluate">
              <strong>评估并刷新排行</strong>
              <span>加载所选模型最新权重，完成后归档指标</span>
            </button>
          </div>
          <div class="execution-summary" id="ranking-eval-note">当前准备评估 ECA-TransUNet_R50，使用 CUDA。</div>
          <div class="detail-kicker">执行反馈 <span id="ranking-eval-state">待执行</span></div>
          <pre id="ranking-eval-output" class="job-output">点击评估后，命令、进程 PID、日志路径和返回状态会显示在这里。</pre>
        </section>
    """


def _ranking_table(rows: Iterable[dict[str, str]]) -> str:
    columns = ["rank", "model", "dice", "iou", "hd95"]
    row_list = list(rows)
    if not row_list:
        return '<div class="empty">暂无数据</div>'

    header = "".join(f"<th>{html.escape(column)}</th>" for column in columns)
    body = []
    for row in row_list:
        attrs = " ".join(
            [
                f'data-model="{html.escape(row.get("model", ""), quote=True)}"',
                f'data-rank="{html.escape(row.get("rank", ""), quote=True)}"',
                f'data-dice="{html.escape(row.get("dice", ""), quote=True)}"',
                f'data-iou="{html.escape(row.get("iou", ""), quote=True)}"',
                f'data-hd95="{html.escape(row.get("hd95", ""), quote=True)}"',
                'data-ranking-row="true"',
                'tabindex="0"',
            ]
        )
        body.append(
            f"<tr {attrs}>"
            + "".join(f"<td>{html.escape(row.get(column, ''))}</td>" for column in columns)
            + "</tr>"
        )
    return (
        f'<div class="table-wrap"><table id="ranking-table"><thead><tr>{header}</tr></thead>'
        f"<tbody>{''.join(body)}</tbody></table></div>"
        '<div id="ranking-empty" class="empty compact" hidden>没有匹配模型</div>'
    )


def _table(rows: Iterable[dict[str, str]], columns: list[str]) -> str:
    row_list = list(rows)
    if not row_list:
        return '<div class="empty">暂无数据</div>'
    header = "".join(f"<th>{html.escape(column)}</th>" for column in columns)
    body = []
    for row in row_list:
        body.append(
            "<tr>"
            + "".join(f"<td>{html.escape(row.get(column, ''))}</td>" for column in columns)
            + "</tr>"
        )
    return f"<table><thead><tr>{header}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def _runs_table(runs: list[ExperimentRun]) -> str:
    if not runs:
        return '<div class="empty">暂无数据</div>'
    columns = ["run_id", "model", "dataset", "status"]
    header = "".join(f"<th>{html.escape(column)}</th>" for column in columns)
    rows = []
    for run in runs:
        search_text = " ".join([run.run_id, run.model_name, run.dataset_name, run.status]).lower()
        rows.append(
            f"""
            <tr data-run-row="true"
              data-run-id="{html.escape(run.run_id, quote=True)}"
              data-model="{html.escape(run.model_name, quote=True)}"
              data-dataset="{html.escape(run.dataset_name, quote=True)}"
              data-status="{html.escape(run.status, quote=True)}"
              data-search-text="{html.escape(search_text, quote=True)}">
              <td>{html.escape(run.run_id)}</td>
              <td>{html.escape(run.model_name)}</td>
              <td>{html.escape(run.dataset_name)}</td>
              <td>{html.escape(run.status)}</td>
            </tr>
            """
        )
    return (
        f'<div class="table-wrap"><table id="runs-table"><thead><tr>{header}</tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table></div>"
        '<div id="runs-empty" class="empty compact" hidden>没有匹配运行记录</div>'
    )


def _execution_runs_table(runs: list[ExperimentRun]) -> str:
    if not runs:
        return (
            '<div class="empty compact">暂无正式运行记录</div>'
            '<div id="execution-runs-empty" class="empty compact" hidden>没有匹配运行记录</div>'
        )
    columns = ["run_id", "model", "dataset", "status"]
    header = "".join(f"<th>{html.escape(column)}</th>" for column in columns)
    rows = []
    for run in runs:
        search_text = " ".join(
            [
                run.run_id,
                run.model_name,
                run.dataset_name,
                run.status,
                run.metrics_path,
                run.report_path,
                run.notes,
            ]
        ).lower()
        rows.append(
            f"""
            <tr data-execution-run-row="true"
              data-run-id="{html.escape(run.run_id, quote=True)}"
              data-model="{html.escape(run.model_name, quote=True)}"
              data-dataset="{html.escape(run.dataset_name, quote=True)}"
              data-status="{html.escape(run.status, quote=True)}"
              data-created-at="{html.escape(run.created_at, quote=True)}"
              data-metrics-path="{html.escape(run.metrics_path, quote=True)}"
              data-report-path="{html.escape(run.report_path, quote=True)}"
              data-notes="{html.escape(run.notes, quote=True)}"
              data-search-text="{html.escape(search_text, quote=True)}">
              <td>{html.escape(run.run_id)}</td>
              <td>{html.escape(run.model_name)}</td>
              <td>{html.escape(run.dataset_name)}</td>
              <td>{html.escape(run.status)}</td>
            </tr>
            """
        )
    return (
        f'<div class="table-wrap"><table id="execution-run-table"><thead><tr>{header}</tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table></div>"
        '<div id="execution-runs-empty" class="empty compact" hidden>没有匹配运行记录</div>'
    )


def _script() -> str:
    return """
    const PAGE_ALIASES = {
      workflow: "overview",
      quality: "runs"
    };
    const LEGACY_JOB_STATUS_ENDPOINT = "/api/job-status";
    const EXECUTION_HISTORY_KEY = "medseg.execution.history.v1";
    let jobStatusTimer = null;
    let executionHistory = [];

    function getPages() {
      return Array.from(document.querySelectorAll("[data-page]"));
    }

    function normalizePageId(pageId) {
      const cleaned = String(pageId || "").replace(/^#/, "");
      const mapped = PAGE_ALIASES[cleaned] || cleaned || "overview";
      const pages = getPages();
      return pages.some(function (page) { return page.dataset.page === mapped; }) ? mapped : "overview";
    }

    function showPage(pageId, options) {
      const settings = options || {};
      const pages = getPages();
      const activeId = normalizePageId(pageId);
      let activeLabel = "概览";
      pages.forEach(function (page) {
        const active = page.dataset.page === activeId;
        page.hidden = !active;
        if (active) activeLabel = page.dataset.pageLabel || page.id;
      });
      document.querySelectorAll("[data-page-link]").forEach(function (link) {
        const active = link.dataset.pageLink === activeId;
        link.classList.toggle("active", active);
        if (active) link.setAttribute("aria-current", "page");
        else link.removeAttribute("aria-current");
      });
      updatePageControls(activeId, activeLabel);
      if (settings.push && window.location.hash !== "#" + activeId) {
        window.history.pushState(null, "", "#" + activeId);
      }
      window.scrollTo(0, 0);
      window.requestAnimationFrame(function () { window.scrollTo(0, 0); });
    }

    function updatePageControls(activeId, activeLabel) {
      const pages = getPages();
      const index = pages.findIndex(function (page) { return page.dataset.page === activeId; });
      const indicator = document.getElementById("page-indicator");
      const previous = document.getElementById("page-prev");
      const next = document.getElementById("page-next");
      if (indicator) indicator.textContent = activeLabel + " · " + (index + 1) + "/" + pages.length;
      if (previous) previous.disabled = index <= 0;
      if (next) next.disabled = index >= pages.length - 1;
      renderPageDots(activeId);
    }

    function renderPageDots(activeId) {
      const target = document.getElementById("page-dots");
      if (!target) return;
      const pages = getPages();
      target.innerHTML = pages.map(function (page) {
        const active = page.dataset.page === activeId ? " active" : "";
        const label = page.dataset.pageLabel || page.id;
        return '<button type="button" class="page-dot' + active + '" data-dot-page="' + page.dataset.page + '" title="' + escapeHtml(label) + '"></button>';
      }).join("");
      target.querySelectorAll("[data-dot-page]").forEach(function (button) {
        button.addEventListener("click", function () { showPage(button.dataset.dotPage, { push: true }); });
      });
    }

    function movePage(step) {
      const pages = getPages();
      const activeId = normalizePageId(window.location.hash || "overview");
      const index = pages.findIndex(function (page) { return page.dataset.page === activeId; });
      const nextIndex = Math.min(Math.max(index + step, 0), pages.length - 1);
      showPage(pages[nextIndex].dataset.page, { push: true });
    }

    function setupPaging() {
      document.querySelectorAll("[data-page-link]").forEach(function (link) {
        link.addEventListener("click", function (event) {
          event.preventDefault();
          showPage(link.dataset.pageLink, { push: true });
        });
      });
      showPage(window.location.hash || "overview");
      window.addEventListener("hashchange", function () {
        showPage(window.location.hash || "overview");
      });
      const previous = document.getElementById("page-prev");
      const next = document.getElementById("page-next");
      if (previous) previous.addEventListener("click", function () { movePage(-1); });
      if (next) next.addEventListener("click", function () { movePage(1); });
    }

    function filterRanking() {
      const input = document.getElementById("model-filter");
      const table = document.getElementById("ranking-table");
      if (!input || !table) return;
      const query = input.value.trim().toLowerCase();
      const diceInput = document.getElementById("dice-threshold");
      const hd95Input = document.getElementById("hd95-threshold");
      const minDice = diceInput && diceInput.value.trim() !== "" ? Number(diceInput.value) : null;
      const maxHd95 = hd95Input && hd95Input.value.trim() !== "" ? Number(hd95Input.value) : null;
      let visible = 0;
      table.querySelectorAll("tbody tr").forEach(function (row) {
        const model = (row.dataset.model || "").toLowerCase();
        const dice = Number(row.dataset.dice);
        const hd95 = Number(row.dataset.hd95);
        const matchesQuery = query === "" || model.includes(query);
        const matchesDice = minDice === null || !Number.isFinite(minDice) || Number.isFinite(dice) && dice >= minDice;
        const matchesHd95 = maxHd95 === null || !Number.isFinite(maxHd95) || Number.isFinite(hd95) && hd95 <= maxHd95;
        const show = matchesQuery && matchesDice && matchesHd95;
        row.hidden = !show;
        if (show) visible += 1;
      });
      const count = document.getElementById("ranking-count");
      if (count) count.textContent = visible + " 个模型";
      const empty = document.getElementById("ranking-empty");
      if (empty) empty.hidden = visible !== 0;
    }

    function sortRanking(metric) {
      const table = document.getElementById("ranking-table");
      if (!table) return;
      const tbody = table.querySelector("tbody");
      const lowerIsBetter = metric === "hd95" || metric === "rank";
      const rows = Array.from(tbody.querySelectorAll("tr"));
      rows.sort(function (left, right) {
        const leftValue = Number(left.dataset[metric]);
        const rightValue = Number(right.dataset[metric]);
        if (Number.isFinite(leftValue) && Number.isFinite(rightValue)) {
          return lowerIsBetter ? leftValue - rightValue : rightValue - leftValue;
        }
        return (left.dataset.model || "").localeCompare(right.dataset.model || "");
      });
      rows.forEach(function (row) { tbody.appendChild(row); });
      document.querySelectorAll("[data-sort]").forEach(function (button) {
        button.classList.toggle("active", button.dataset.sort === metric);
      });
      filterRanking();
    }

    function selectRankingRow(row) {
      if (!row) return;
      document.querySelectorAll("[data-ranking-row]").forEach(function (item) {
        item.classList.toggle("selected-row", item === row);
      });
      const detail = document.getElementById("ranking-detail");
      const copyButton = document.getElementById("copy-selected-ranking");
      const csvLine = [row.dataset.rank || "", row.dataset.model || "", row.dataset.dice || "", row.dataset.iou || "", row.dataset.hd95 || ""].join(",");
      if (copyButton) {
        copyButton.disabled = false;
        copyButton.dataset.copyText = "rank,model,dice,iou,hd95\\n" + csvLine;
      }
      if (detail) {
        detail.innerHTML = [
          '<div class="detail-kicker">模型详情</div>',
          '<h3>' + escapeHtml(row.dataset.model || "-") + '</h3>',
          '<dl class="detail-list">',
          '<div><dt>Rank</dt><dd>' + escapeHtml(row.dataset.rank || "-") + '</dd></div>',
          '<div><dt>Dice</dt><dd>' + escapeHtml(row.dataset.dice || "-") + '</dd></div>',
          '<div><dt>IoU</dt><dd>' + escapeHtml(row.dataset.iou || "-") + '</dd></div>',
          '<div><dt>HD95</dt><dd>' + escapeHtml(row.dataset.hd95 || "-") + '</dd></div>',
          '</dl>',
          '<button type="button" id="copy-selected-ranking" data-copy-text="' + escapeHtml("rank,model,dice,iou,hd95\\n" + csvLine) + '">复制选中指标</button>'
        ].join("");
      }
    }

    function filterDataSources() {
      const query = ((document.getElementById("data-source-filter") || {}).value || "").trim().toLowerCase();
      const status = ((document.getElementById("data-status-filter") || {}).value || "").trim().toLowerCase();
      let visible = 0;
      document.querySelectorAll("[data-source-card]").forEach(function (card) {
        const text = card.dataset.searchText || "";
        const cardStatus = (card.dataset.status || "").toLowerCase();
        const show = (!query || text.includes(query)) && (!status || cardStatus.includes(status));
        card.hidden = !show;
        if (show) visible += 1;
      });
      setTextById("data-source-count", visible + " 项");
    }

    function selectDataSource(card) {
      if (!card) return;
      document.querySelectorAll("[data-source-card]").forEach(function (item) {
        item.classList.toggle("selected-card", item === card);
      });
      const detail = document.getElementById("data-source-detail");
      const links = (card.dataset.links || "").split("|").map(function (item) { return item.trim(); }).filter(Boolean);
      if (detail) {
        detail.innerHTML = [
          '<div class="detail-kicker">' + escapeHtml(card.dataset.role || "数据来源") + '</div>',
          '<h3>' + escapeHtml(card.dataset.dataset || "-") + '</h3>',
          '<p>' + escapeHtml(card.dataset.source || "-") + '</p>',
          '<dl class="detail-list">',
          '<div><dt>规模</dt><dd>' + escapeHtml(card.dataset.records || "-") + '</dd></div>',
          '<div><dt>状态</dt><dd>' + escapeHtml(card.dataset.status || "-") + '</dd></div>',
          '<div><dt>链接</dt><dd>' + escapeHtml(links.join("\\n") || "-") + '</dd></div>',
          '</dl>',
          '<div class="detail-actions">',
          '<button type="button" data-copy-text="' + escapeHtml((card.dataset.dataset || "") + "\\n" + (card.dataset.source || "") + "\\n" + links.join("\\n")) + '">复制来源</button>',
          '<button type="button" data-navigate="execution">去训练页</button>',
          '</div>'
        ].join("");
      }
    }

    function filterCommands() {
      const input = document.getElementById("data-command-filter");
      const query = input ? input.value.trim().toLowerCase() : "";
      let visible = 0;
      document.querySelectorAll("#page-data [data-command-row]").forEach(function (row) {
        const show = !query || (row.dataset.searchText || "").includes(query);
        row.hidden = !show;
        if (show) visible += 1;
      });
      setTextById("data-command-count", visible + " 条命令");
    }

    function filterRuns() {
      const input = document.getElementById("run-filter");
      const statusInput = document.getElementById("run-status-filter");
      const query = input ? input.value.trim().toLowerCase() : "";
      const status = statusInput ? statusInput.value.trim().toLowerCase() : "";
      let visible = 0;
      document.querySelectorAll("[data-run-row]").forEach(function (row) {
        const text = row.dataset.searchText || "";
        const rowStatus = (row.dataset.status || "").toLowerCase();
        const show = (!query || text.includes(query)) && (!status || rowStatus === status);
        row.hidden = !show;
        if (show) visible += 1;
      });
      setTextById("run-count", visible + " 条记录");
      const empty = document.getElementById("runs-empty");
      if (empty) empty.hidden = visible !== 0;
    }

    function selectRunRow(row) {
      if (!row) return;
      document.querySelectorAll("[data-run-row]").forEach(function (item) {
        item.classList.toggle("selected-row", item === row);
      });
      const detail = document.getElementById("run-detail");
      if (detail) {
        detail.innerHTML = [
          '<div class="detail-kicker">运行详情</div>',
          '<h3>' + escapeHtml(row.dataset.runId || "-") + '</h3>',
          '<dl class="detail-list">',
          '<div><dt>模型</dt><dd>' + escapeHtml(row.dataset.model || "-") + '</dd></div>',
          '<div><dt>数据集</dt><dd>' + escapeHtml(row.dataset.dataset || "-") + '</dd></div>',
          '<div><dt>状态</dt><dd>' + escapeHtml(row.dataset.status || "-") + '</dd></div>',
          '</dl>',
          '<button type="button" data-copy-text="' + escapeHtml(row.dataset.runId || "") + '">复制 Run ID</button>'
        ].join("");
      }
    }

    function filterExecutionRuns() {
      const input = document.getElementById("execution-run-filter");
      const statusInput = document.getElementById("execution-run-status-filter");
      const query = input ? input.value.trim().toLowerCase() : "";
      const status = statusInput ? statusInput.value.trim().toLowerCase() : "";
      let visible = 0;
      document.querySelectorAll("[data-execution-run-row]").forEach(function (row) {
        const text = row.dataset.searchText || "";
        const rowStatus = (row.dataset.status || "").toLowerCase();
        const show = (!query || text.includes(query)) && (!status || rowStatus === status);
        row.hidden = !show;
        if (show) visible += 1;
      });
      setTextById("execution-run-count", visible + " 条正式记录");
      const empty = document.getElementById("execution-runs-empty");
      if (empty) empty.hidden = visible !== 0;
    }

    function selectExecutionRunRow(row) {
      if (!row) return;
      document.querySelectorAll("[data-execution-run-row]").forEach(function (item) {
        item.classList.toggle("selected-row", item === row);
      });
      const detail = document.getElementById("execution-run-detail");
      if (!detail) return;
      detail.innerHTML = [
        '<div class="detail-kicker">已归档运行</div>',
        '<h3>' + escapeHtml(row.dataset.runId || "-") + '</h3>',
        '<dl class="detail-list">',
        '<div><dt>模型</dt><dd>' + escapeHtml(row.dataset.model || "-") + '</dd></div>',
        '<div><dt>数据集</dt><dd>' + escapeHtml(row.dataset.dataset || "-") + '</dd></div>',
        '<div><dt>状态</dt><dd>' + escapeHtml(row.dataset.status || "-") + '</dd></div>',
        '<div><dt>时间</dt><dd>' + escapeHtml(row.dataset.createdAt || "-") + '</dd></div>',
        '<div><dt>指标</dt><dd>' + escapeHtml(row.dataset.metricsPath || "-") + '</dd></div>',
        '<div><dt>报告</dt><dd>' + escapeHtml(row.dataset.reportPath || "-") + '</dd></div>',
        '<div><dt>备注</dt><dd>' + escapeHtml(row.dataset.notes || "-") + '</dd></div>',
        '</dl>',
        '<div class="detail-actions">',
        '<button type="button" data-copy-text="' + escapeHtml(row.dataset.runId || "") + '">复制 Run ID</button>',
        '<button type="button" data-copy-text="' + escapeHtml(row.dataset.metricsPath || "") + '">复制指标路径</button>',
        '</div>'
      ].join("");
    }

    function searchReport() {
      const input = document.getElementById("report-search");
      const body = document.getElementById("report-body");
      const count = document.getElementById("report-match-count");
      if (!input || !body) return;
      const query = input.value.trim();
      const text = body.textContent || "";
      if (!query) {
        if (count) count.textContent = "等待搜索";
        body.dataset.searchHit = "";
        return;
      }
      const matches = text.toLowerCase().split(query.toLowerCase()).length - 1;
      if (count) count.textContent = matches + " 处匹配";
      body.dataset.searchHit = matches > 0 ? "true" : "false";
    }

    function copyTextValue(button, text, message) {
      const value = text !== undefined ? text : (button ? button.dataset.copyText : "");
      if (!value) return;
      const finish = function () {
        const original = button ? button.textContent : "";
        if (button) {
          button.textContent = "已复制";
          window.setTimeout(function () { button.textContent = original; }, 1200);
        }
        setToolMessage(message || "内容已复制");
      };
      if (navigator.clipboard && window.isSecureContext) {
        navigator.clipboard.writeText(value).then(finish).catch(function () {
          fallbackCopy(value, finish);
        });
      } else {
        fallbackCopy(value, finish);
      }
    }

    function copyCommand(button) {
      const command = button.dataset.copyCommand || "";
      if (!command) return;
      const finish = function () {
        const original = button.textContent;
        button.textContent = "已复制";
        setToolMessage("命令已复制到剪贴板");
        window.setTimeout(function () { button.textContent = original; }, 1200);
      };
      if (navigator.clipboard && window.isSecureContext) {
        navigator.clipboard.writeText(command).then(finish).catch(function () {
          fallbackCopy(command, finish);
        });
      } else {
        fallbackCopy(command, finish);
      }
    }

    function fallbackCopy(text, onDone) {
      const textarea = document.createElement("textarea");
      textarea.value = text;
      textarea.setAttribute("readonly", "readonly");
      textarea.style.position = "fixed";
      textarea.style.left = "-9999px";
      document.body.appendChild(textarea);
      textarea.select();
      try {
        document.execCommand("copy");
        onDone();
      } catch (error) {
        setToolMessage("复制失败，请手动选择命令文本");
      } finally {
        document.body.removeChild(textarea);
      }
    }

    function trainingJobForModel(modelValue) {
      const jobs = {
        vnet_baseline: "train_configured_vnet_baseline_cuda",
        transunet_r50: "train_configured_transunet_r50_cuda",
        transunet_se: "train_configured_transunet_se_cuda",
        transunet_eca: "train_configured_transunet_eca_cuda",
        transunet_attention_skip: "train_configured_transunet_attention_skip_cuda",
        transunet_attention_skip_focal: "train_configured_transunet_attention_skip_focal_cuda"
      };
      return jobs[modelValue] || "train_configured_vnet_baseline_cuda";
    }

    function evaluationJobForModel(modelValue) {
      const jobs = {
        vnet_baseline: "eval_configured_vnet_baseline_cuda",
        transunet_r50: "eval_configured_transunet_r50_cuda",
        transunet_se: "eval_configured_transunet_se_cuda",
        transunet_eca: "eval_configured_transunet_eca_cuda",
        transunet_attention_skip: "eval_configured_transunet_attention_skip_cuda",
        transunet_attention_skip_focal: "eval_configured_transunet_attention_skip_focal_cuda"
      };
      return jobs[modelValue] || "eval_configured_vnet_baseline_cuda";
    }

    function currentTrainingJob() {
      const model = document.getElementById("training-model");
      return trainingJobForModel(model && model.value);
    }

    function currentEvaluationJob() {
      const model = document.getElementById("training-model");
      return evaluationJobForModel(model && model.value);
    }

    function collectTrainingConfig() {
      const read = function (id, fallback) {
        const element = document.getElementById(id);
        return element && element.value !== "" ? element.value : fallback;
      };
      return {
        model: read("training-model", "vnet_baseline"),
        dataset: read("training-dataset", "official_synapse"),
        train_slice_limit: read("train-slice-limit", "1000"),
        max_epochs: read("max-epochs", "50"),
        batch_size: read("batch-size", "1"),
        device: read("training-device", "cuda"),
        base_lr: read("base-lr", "0.001"),
        seed: read("training-seed", "2026"),
        checkpoint_interval: read("checkpoint-interval", "1"),
        progress_interval: read("progress-interval", "10")
      };
    }

    function collectRankingEvaluationConfig() {
      const read = function (id, fallback) {
        const element = document.getElementById(id);
        return element && element.value !== "" ? element.value : fallback;
      };
      return {
        model: read("ranking-eval-model", "transunet_eca"),
        dataset: "official_synapse",
        train_slice_limit: "1000",
        max_epochs: "50",
        batch_size: "1",
        device: read("ranking-eval-device", "cuda"),
        base_lr: "0.001",
        seed: "2026",
        checkpoint_interval: "1",
        progress_interval: "10"
      };
    }

    function updateRankingEvaluationJob() {
      const params = collectRankingEvaluationConfig();
      const button = document.getElementById("ranking-evaluate-model");
      if (button) button.dataset.runJob = evaluationJobForModel(params.model);
      const note = document.getElementById("ranking-eval-note");
      if (note) {
        const modelNames = {
          vnet_baseline: "V-Net baseline",
          transunet_r50: "TransUNet_R50",
          transunet_se: "SE-TransUNet_R50",
          transunet_eca: "ECA-TransUNet_R50",
          transunet_attention_skip: "Attention Skip TransUNet_R50",
          transunet_attention_skip_focal: "Attention Skip + Focal Loss TransUNet_R50"
        };
        note.textContent = "当前准备评估 " + (modelNames[params.model] || params.model) + "，使用 " + params.device.toUpperCase() + "。";
      }
    }

    function updateTrainingJobForModel() {
      const params = collectTrainingConfig();
      const job = currentTrainingJob();
      document.querySelectorAll(".configured-train-button").forEach(function (button) {
        button.dataset.runJob = job;
      });
      document.querySelectorAll(".configured-eval-button").forEach(function (button) {
        button.dataset.runJob = currentEvaluationJob();
      });
      const monitorSelect = document.getElementById("monitor-job-select");
      if (monitorSelect && monitorSelect.value.indexOf("train_configured_") === 0) {
        monitorSelect.value = job;
      }
      const note = document.getElementById("training-model-note");
      if (note) {
        const modelNames = {
          vnet_baseline: "V-Net baseline",
          transunet_r50: "TransUNet_R50",
          transunet_se: "SE-TransUNet_R50",
          transunet_eca: "ECA-TransUNet_R50",
          transunet_attention_skip: "Attention Skip TransUNet_R50",
          transunet_attention_skip_focal: "Attention Skip + Focal Loss TransUNet_R50"
        };
        const modelName = modelNames[params.model] || "V-Net baseline";
        note.textContent = "当前准备运行 " + modelName + "：" + params.train_slice_limit + " 个训练切片，" + params.max_epochs + " epochs，设备 " + params.device.toUpperCase() + "。";
      }
    }

    async function runBackendJob(button) {
      const rankingPanel = button.closest("#ranking-eval-panel");
      if (rankingPanel) updateRankingEvaluationJob();
      else updateTrainingJobForModel();
      const job = button.dataset.runJob;
      if (!job) return;
      const params = rankingPanel ? collectRankingEvaluationConfig() : collectTrainingConfig();
      params.run_mode = button.dataset.runMode || "start";
      const output = rankingPanel ? document.getElementById("ranking-eval-output") : document.getElementById("job-output");
      const scopedJobState = function (message) {
        setJobState(message);
        const rankingState = document.getElementById("ranking-eval-state");
        if (rankingPanel && rankingState) rankingState.textContent = message;
      };
      const buttons = Array.from(document.querySelectorAll("[data-run-job]"));
      const original = button.innerHTML;
      buttons.forEach(function (item) { item.disabled = true; item.classList.remove("active"); });
      button.classList.add("active");
      button.innerHTML = "<strong>运行中</strong><span>请等待后端返回日志</span>";
      setJobState("运行中");
      if (rankingPanel) scopedJobState("运行中");
      if (output) output.textContent = "正在调用本地执行服务 /api/run ...";
      try {
        const response = await fetch("/api/run", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ job: job, params: params })
        });
        const text = await response.text();
        let data;
        try {
          data = JSON.parse(text);
        } catch (error) {
          throw new Error("当前页面没有连接到本地执行服务。请用 python -m vit_medseg_lab.cli serve --directory work --port 8765 启动。");
        }
        renderJobResult(data, output);
        recordExecutionResult(data);
        if (data.background && data.job) {
          setSelectedMonitorJob(data.monitor_job || data.job);
          startJobStatusPolling(data.monitor_job || data.job);
        }
        const successText = params.run_mode === "dry_run" ? "预检完成" : "任务完成";
        setJobState(data.blocked_by_running_job ? "已有训练运行" : (data.ok ? successText : "任务失败"));
        if (rankingPanel) scopedJobState(data.blocked_by_running_job ? "已有训练运行" : (data.ok ? successText : "任务失败"));
      } catch (error) {
        if (output) {
          output.textContent = [
            "无法执行网页任务。",
            "",
            String(error && error.message ? error.message : error),
            "",
            "启动方式：",
            "python -m vit_medseg_lab.cli serve --directory work --port 8765"
          ].join("\\n");
        }
        setJobState("服务未连接");
        if (rankingPanel) scopedJobState("服务未连接");
      } finally {
        buttons.forEach(function (item) { item.disabled = false; });
        button.classList.remove("active");
        button.innerHTML = original;
      }
    }

    function renderJobResult(data, output) {
      if (!output) return;
      const lines = [];
      const resultStatus = data.blocked_by_running_job ? "状态: 已阻止重复启动" : (data.ok ? "状态: 成功" : "状态: 失败");
      lines.push(resultStatus + " · " + (data.label || data.job || "-"));
      if (data.description) lines.push("说明: " + data.description);
      if (data.duration_seconds !== undefined) lines.push("耗时: " + data.duration_seconds + " 秒");
      if (data.returncode !== undefined && data.returncode !== null) lines.push("退出码: " + data.returncode);
      if (data.background) lines.push("后台任务: 是");
      if (data.pid) lines.push("进程 PID: " + data.pid);
      if (data.already_running) lines.push("状态: 已在运行，本次未重复启动");
      if (data.blocked_by_running_job) lines.push("保护: 已有 CUDA 训练在运行，本次没有启动新训练");
      if (data.blocking_label) lines.push("占用任务: " + data.blocking_label);
      if (data.blocking_pid) lines.push("占用 PID: " + data.blocking_pid);
      if (data.pid_file) lines.push("PID 文件: " + data.pid_file);
      if (data.stdout_log) lines.push("stdout 日志: " + data.stdout_log);
      if (data.stderr_log) lines.push("stderr 日志: " + data.stderr_log);
      if (data.cwd) lines.push("工作目录: " + data.cwd);
      if (Array.isArray(data.command)) lines.push("命令: " + data.command.join(" "));
      if (data.error) lines.push("错误: " + data.error);
      if (data.stdout) {
        lines.push("");
        lines.push("----- stdout -----");
        lines.push(data.stdout.trim());
      }
      if (data.stderr) {
        lines.push("");
        lines.push("----- stderr -----");
        lines.push(data.stderr.trim());
      }
      output.textContent = lines.join("\\n");
    }

    function loadExecutionHistory() {
      try {
        const raw = window.localStorage ? window.localStorage.getItem(EXECUTION_HISTORY_KEY) : "";
        const parsed = raw ? JSON.parse(raw) : [];
        executionHistory = Array.isArray(parsed) ? parsed : [];
      } catch (error) {
        executionHistory = [];
      }
      renderExecutionHistory();
    }

    function saveExecutionHistory() {
      try {
        if (window.localStorage) {
          window.localStorage.setItem(EXECUTION_HISTORY_KEY, JSON.stringify(executionHistory.slice(0, 20)));
        }
      } catch (error) {
        // localStorage can be unavailable in restricted browser contexts.
      }
    }

    function recordExecutionResult(data) {
      if (!data || !data.job) return;
      const command = Array.isArray(data.command) ? data.command.join(" ") : "";
      const record = {
        id: String(Date.now()),
        time: new Date().toLocaleString(),
        job: data.job || "",
        label: data.label || data.job || "",
        status: data.blocked_by_running_job ? "blocked" : (data.ok ? "ok" : "failed"),
        background: Boolean(data.background),
        pid: data.pid || data.blocking_pid || "",
        duration: data.duration_seconds !== undefined ? data.duration_seconds : "",
        stdoutLog: data.stdout_log || "",
        stderrLog: data.stderr_log || "",
        error: data.error || "",
        command: command,
        stdout: (data.stdout || "").trim().slice(-1600),
        stderr: (data.stderr || "").trim().slice(-1600)
      };
      executionHistory = [record].concat(executionHistory).slice(0, 20);
      saveExecutionHistory();
      renderExecutionHistory(record.id);
    }

    function renderExecutionHistory(selectedId) {
      const target = document.getElementById("execution-history-list");
      const empty = document.getElementById("execution-history-empty");
      setTextById("execution-history-count", executionHistory.length + " 条");
      if (!target) return;
      if (!executionHistory.length) {
        target.innerHTML = "";
        if (empty) empty.hidden = false;
        return;
      }
      if (empty) empty.hidden = true;
      target.innerHTML = executionHistory.map(function (record, index) {
        const active = selectedId === record.id ? " selected-history" : "";
        return [
          '<button type="button" class="execution-history-item' + active + '" data-execution-history-index="' + index + '">',
          '<strong>' + escapeHtml(record.label || record.job || "-") + '</strong>',
          '<span>' + escapeHtml(record.time || "-") + ' · ' + escapeHtml(record.status || "-") + (record.pid ? ' · PID ' + escapeHtml(record.pid) : '') + '</span>',
          '</button>'
        ].join("");
      }).join("");
      target.querySelectorAll("[data-execution-history-index]").forEach(function (button) {
        button.addEventListener("click", function () {
          const index = Number(button.dataset.executionHistoryIndex);
          selectExecutionHistoryItem(executionHistory[index]);
          target.querySelectorAll(".execution-history-item").forEach(function (item) {
            item.classList.toggle("selected-history", item === button);
          });
        });
      });
      const selected = executionHistory.find(function (record) { return record.id === selectedId; }) || executionHistory[0];
      selectExecutionHistoryItem(selected);
    }

    function selectExecutionHistoryItem(record) {
      const detail = document.getElementById("execution-history-detail");
      if (!detail || !record) return;
      detail.innerHTML = [
        '<div class="detail-kicker">网页执行结果</div>',
        '<h3>' + escapeHtml(record.label || record.job || "-") + '</h3>',
        '<dl class="detail-list">',
        '<div><dt>任务</dt><dd>' + escapeHtml(record.job || "-") + '</dd></div>',
        '<div><dt>状态</dt><dd>' + escapeHtml(record.status || "-") + '</dd></div>',
        '<div><dt>时间</dt><dd>' + escapeHtml(record.time || "-") + '</dd></div>',
        '<div><dt>PID</dt><dd>' + escapeHtml(record.pid || "-") + '</dd></div>',
        '<div><dt>耗时</dt><dd>' + escapeHtml(record.duration === "" ? "-" : record.duration + " 秒") + '</dd></div>',
        '<div><dt>stdout</dt><dd>' + escapeHtml(record.stdoutLog || "-") + '</dd></div>',
        '<div><dt>stderr</dt><dd>' + escapeHtml(record.stderrLog || "-") + '</dd></div>',
        '</dl>',
        record.command ? '<pre class="history-output">' + escapeHtml(record.command) + '</pre>' : '',
        record.error ? '<pre class="history-output error-output">' + escapeHtml(record.error) + '</pre>' : '',
        record.stdout ? '<pre class="history-output">' + escapeHtml(record.stdout) + '</pre>' : '',
        record.stderr ? '<pre class="history-output error-output">' + escapeHtml(record.stderr) + '</pre>' : ''
      ].join("");
    }

    function selectedMonitorJob() {
      const select = document.getElementById("monitor-job-select");
      return select && select.value ? select.value : currentTrainingJob();
    }

    function setSelectedMonitorJob(job) {
      const select = document.getElementById("monitor-job-select");
      if (!select || !job) return;
      const option = Array.from(select.options).find(function (item) { return item.value === job; });
      if (option) select.value = job;
    }

    function stopJobStatusPolling() {
      if (jobStatusTimer) {
        window.clearInterval(jobStatusTimer);
        jobStatusTimer = null;
      }
    }

    function startJobStatusPolling(job) {
      const targetJob = job || selectedMonitorJob();
      setSelectedMonitorJob(targetJob);
      stopJobStatusPolling();
      refreshJobStatus(targetJob);
      const autoRefresh = document.getElementById("monitor-auto-refresh");
      if (autoRefresh && !autoRefresh.checked) return;
      jobStatusTimer = window.setInterval(function () {
        refreshJobStatus(selectedMonitorJob());
      }, 3000);
    }

    async function refreshJobStatus(job) {
      const targetJob = job || selectedMonitorJob();
      setSelectedMonitorJob(targetJob);
      const output = document.getElementById("training-status-output");
      const state = document.getElementById("training-feedback-state");
      if (state) state.textContent = "正在刷新";
      try {
        const response = await fetch("/api/training-monitor?job=" + encodeURIComponent(targetJob));
        const text = await response.text();
        const data = JSON.parse(text);
        renderTrainingMonitor(data, output);
        renderExecutionMetrics(data);
        if (state) state.textContent = data.running ? "运行中" : "未运行";
        const autoRefresh = document.getElementById("monitor-auto-refresh");
        if (!data.running && jobStatusTimer && autoRefresh && !autoRefresh.checked) {
          stopJobStatusPolling();
        }
      } catch (error) {
        if (output) output.textContent = "无法读取训练反馈：\\n" + String(error && error.message ? error.message : error);
        if (state) state.textContent = "反馈失败";
      }
    }

    function renderJobStatus(data, output) {
      if (!output) return;
      const lines = [];
      lines.push("任务: " + (data.label || data.job || "-"));
      lines.push("运行状态: " + (data.running ? "运行中" : "未运行"));
      if (data.pid) lines.push("PID: " + data.pid);
      if (data.updated_at) lines.push("更新时间: " + data.updated_at);
      if (data.snapshot_path) lines.push("输出目录: " + data.snapshot_path);
      if (data.stdout_log) lines.push("stdout 日志: " + data.stdout_log);
      if (data.stderr_log) lines.push("stderr 日志: " + data.stderr_log);
      if (Array.isArray(data.checkpoints) && data.checkpoints.length) {
        lines.push("");
        lines.push("----- 权重文件 -----");
        data.checkpoints.slice(0, 8).forEach(function (checkpoint) {
          lines.push(checkpoint.modified_time + "  " + checkpoint.name + "  " + checkpoint.size_bytes + " bytes");
        });
      } else {
        lines.push("");
        lines.push("权重文件: 暂无");
      }
      if (data.stdout_tail) {
        lines.push("");
        lines.push("----- stdout tail -----");
        lines.push(data.stdout_tail.trim());
      }
      if (data.stderr_tail) {
        lines.push("");
        lines.push("----- stderr tail -----");
        lines.push(data.stderr_tail.trim());
      }
      if (data.error) lines.push("错误: " + data.error);
      output.textContent = lines.join("\\n");
    }

    function renderExecutionMetrics(data) {
      const panel = document.getElementById("execution-metrics-panel");
      if (!panel) return;
      setTextById("execution-metrics-model", panel.dataset.model || "-");
      setTextById("execution-dice-value", panel.dataset.dice || "-");
      setTextById("execution-iou-value", panel.dataset.iou || "-");
      setTextById("execution-hd95-value", panel.dataset.hd95 || "-");
      setTextById("execution-metrics-path", panel.dataset.metricsPath || "-");
      if (data && data.updated_at) {
        setTextById("monitor-updated-value", data.updated_at);
      }
    }

    function renderTrainingMonitor(data, output) {
      const progress = data.progress || {};
      const latest = progress.latest || {};
      const runningText = data.running ? "运行中" : "未运行";
      setTextById("monitor-running-value", runningText);
      setTextById("monitor-pid-value", data.pid || "-");
      setTextById("monitor-iteration-value", formatIteration(latest));
      setTextById("monitor-loss-value", formatNumber(latest.loss, 4));
      setTextById("monitor-progress-value", progress.progress_percent !== null && progress.progress_percent !== undefined ? formatNumber(progress.progress_percent, 1) + "%" : "-");
      setTextById("monitor-eta-value", formatDuration(progress.eta_seconds));
      setTextById("monitor-speed-value", formatSpeed(progress.iterations_per_second));
      setTextById("monitor-elapsed-value", formatDuration(progress.elapsed_seconds));
      setTextById("monitor-updated-value", data.updated_at || "-");
      setTextById("training-feedback-state", runningText);
      renderOverviewTrainingSummary(data);
      renderProgressBar(progress);
      renderGpuStatus(data.gpu || {});
      renderCheckpointList(data.checkpoints || []);
      drawLossChart(progress.loss_series || []);

      if (!output) return;
      const lines = [];
      lines.push("任务: " + (data.label || data.job || "-"));
      lines.push("运行状态: " + runningText);
      if (data.pid) lines.push("PID: " + data.pid);
      if (data.updated_at) lines.push("更新时间: " + data.updated_at);
      if (data.snapshot_path) lines.push("输出目录: " + data.snapshot_path);
      if (latest.iteration) lines.push("当前迭代: " + formatIteration(latest));
      if (latest.loss !== undefined) lines.push("最新 loss: " + formatNumber(latest.loss, 6));
      if (progress.progress_percent !== null && progress.progress_percent !== undefined) {
        lines.push("完成比例: " + formatNumber(progress.progress_percent, 1) + "%");
      }
      if (progress.elapsed_seconds !== null && progress.elapsed_seconds !== undefined) {
        lines.push("已用时: " + formatDuration(progress.elapsed_seconds));
      }
      if (progress.iterations_per_second !== null && progress.iterations_per_second !== undefined) {
        lines.push("训练速度: " + formatSpeed(progress.iterations_per_second));
      }
      if (progress.eta_seconds !== null && progress.eta_seconds !== undefined) {
        lines.push("预计剩余: " + formatDuration(progress.eta_seconds));
      }
      if (progress.estimated_finish_time) {
        lines.push("预计完成: " + progress.estimated_finish_time);
      }
      if (data.suppressed_stderr_progress_lines) {
        lines.push("已隐藏 tqdm 进度条: " + data.suppressed_stderr_progress_lines + " 行");
      }
      if (Array.isArray(data.checkpoints) && data.checkpoints.length) {
        lines.push("");
        lines.push("权重文件:");
        data.checkpoints.slice(0, 5).forEach(function (checkpoint) {
          lines.push(checkpoint.modified_time + "  " + checkpoint.name);
        });
      }
      if (data.stderr_tail) {
        lines.push("");
        lines.push("错误日志:");
        lines.push(data.stderr_tail.trim());
      } else {
        lines.push("");
        lines.push("错误日志: 暂无");
      }
      if (data.stdout_tail) {
        lines.push("");
        lines.push("训练日志:");
        lines.push(data.stdout_tail.trim().split(/\\r?\\n/).slice(-12).join("\\n"));
      }
      if (data.error) lines.push("错误: " + data.error);
      output.textContent = lines.join("\\n");
    }

    function setTextById(id, value) {
      const target = document.getElementById(id);
      if (target) target.textContent = value === undefined || value === null || value === "" ? "-" : String(value);
    }

    function renderOverviewTrainingSummary(data) {
      const progress = data.progress || {};
      const checkpoints = Array.isArray(data.checkpoints) ? data.checkpoints : [];
      const percent = progress.progress_percent !== null && progress.progress_percent !== undefined
        ? formatNumber(progress.progress_percent, 1) + "%"
        : (data.running ? "运行中" : "未运行");
      const complete = Number(progress.progress_percent) >= 100 || (!data.running && checkpoints.length > 0 && progress.latest);
      const trainingStatus = data.running ? "训练中" : (complete ? "训练完成" : "未运行");
      const evalStatus = complete ? "已完成评估" : "等待训练完成";
      setTextById("overview-real-training-status", trainingStatus);
      setTextById("overview-real-training-progress", percent);
      setTextById("overview-real-checkpoints", checkpoints.length + " 个");
      setTextById("overview-real-eval-status", evalStatus);
      setTextById("overview-training-progress", percent);
      setTextById("overview-training-eta", formatDuration(progress.eta_seconds));
    }

    function formatNumber(value, digits) {
      const number = Number(value);
      if (!Number.isFinite(number)) return "-";
      return number.toFixed(digits);
    }

    function formatIteration(latest) {
      if (!latest || latest.iteration === undefined || latest.iteration === null) return "-";
      const total = latest.max_iterations ? "/" + latest.max_iterations : "";
      return latest.iteration + total;
    }

    function formatDuration(value) {
      const seconds = Number(value);
      if (!Number.isFinite(seconds) || seconds < 0) return "-";
      const total = Math.round(seconds);
      const days = Math.floor(total / 86400);
      const hours = Math.floor((total % 86400) / 3600);
      const minutes = Math.floor((total % 3600) / 60);
      const secs = total % 60;
      const parts = [];
      if (days) parts.push(days + "天");
      if (hours) parts.push(hours + "小时");
      if (minutes) parts.push(minutes + "分");
      if (!parts.length || (!days && !hours && minutes < 1)) parts.push(secs + "秒");
      return parts.slice(0, 2).join("");
    }

    function formatSpeed(value) {
      const speed = Number(value);
      if (!Number.isFinite(speed) || speed <= 0) return "-";
      return speed.toFixed(speed >= 10 ? 1 : 2) + " iter/s";
    }

    function renderProgressBar(progress) {
      const percent = Number(progress.progress_percent);
      const safePercent = Number.isFinite(percent) ? Math.max(0, Math.min(100, percent)) : 0;
      const bar = document.getElementById("training-progress-bar");
      if (bar) bar.style.width = safePercent + "%";
      const label = document.getElementById("training-progress-label");
      if (label) {
        if (Number.isFinite(percent)) {
          const eta = formatDuration(progress.eta_seconds);
          label.textContent = "训练进度 " + safePercent.toFixed(1) + "%" + (eta !== "-" ? "，预计还需 " + eta : "");
        }
        else label.textContent = "等待训练进度";
      }
    }

    function renderGpuStatus(gpu) {
      const available = Boolean(gpu && gpu.available);
      const gpus = Array.isArray(gpu.gpus) ? gpu.gpus : [];
      const first = gpus[0] || {};
      setTextById("gpu-updated-value", gpu.updated_at || "未刷新");
      if (!available || !gpus.length) {
        setTextById("gpu-utilization-value", "-");
        setTextById("gpu-memory-value", "-");
        setTextById("gpu-temperature-value", "-");
        setTextById("gpu-power-value", "-");
        setTextById("gpu-processes-value", gpu.error ? "GPU 不可用: " + gpu.error : "未检测到 NVIDIA GPU");
        return;
      }
      setTextById("gpu-utilization-value", formatNumber(first.utilization_percent, 0) + "%");
      const used = Number(first.memory_used_mib);
      const total = Number(first.memory_total_mib);
      const memoryText = Number.isFinite(used) && Number.isFinite(total)
        ? Math.round(used) + " / " + Math.round(total) + " MiB"
        : "-";
      setTextById("gpu-memory-value", memoryText);
      setTextById("gpu-temperature-value", formatNumber(first.temperature_c, 0) + " C");
      setTextById("gpu-power-value", formatNumber(first.power_draw_w, 1) + " W");
      const processes = Array.isArray(gpu.processes) ? gpu.processes : [];
      const processTarget = document.getElementById("gpu-processes-value");
      if (!processTarget) return;
      if (!processes.length) {
        processTarget.textContent = "当前没有训练进程占用 GPU";
        return;
      }
      processTarget.textContent = processes.slice(0, 6).map(function (process) {
        return "PID " + process.pid + " · " + process.process_name + " · " + Math.round(Number(process.used_memory_mib) || 0) + " MiB";
      }).join("\\n");
    }

    function renderCheckpointList(checkpoints) {
      const target = document.getElementById("checkpoint-list");
      setTextById("checkpoint-count-value", checkpoints.length + " 个");
      if (!target) return;
      if (!checkpoints.length) {
        target.textContent = "暂无权重文件";
        return;
      }
      target.innerHTML = checkpoints.slice(0, 6).map(function (checkpoint) {
        return '<div class="checkpoint-item"><strong>' + escapeHtml(checkpoint.name || "-") + '</strong><span>' +
          escapeHtml((checkpoint.modified_time || "-") + " · " + Math.round((checkpoint.size_bytes || 0) / 1024) + " KB") +
          '</span></div>';
      }).join("");
    }

    function drawLossChart(series) {
      const canvas = document.getElementById("loss-chart");
      if (!canvas) return;
      const context = canvas.getContext("2d");
      const rect = canvas.getBoundingClientRect();
      const width = Math.max(320, Math.floor(rect.width || canvas.width));
      const height = Math.max(220, Math.floor(rect.height || canvas.height));
      const ratio = window.devicePixelRatio || 1;
      canvas.width = Math.floor(width * ratio);
      canvas.height = Math.floor(height * ratio);
      context.setTransform(ratio, 0, 0, ratio, 0, 0);
      context.clearRect(0, 0, width, height);
      context.fillStyle = "#ffffff";
      context.fillRect(0, 0, width, height);
      const points = (Array.isArray(series) ? series : []).filter(function (item) {
        return Number.isFinite(Number(item.iteration)) && Number.isFinite(Number(item.loss));
      });
      if (!points.length) {
        context.fillStyle = "#657085";
        context.font = "13px Segoe UI, Arial";
        context.fillText("等待 loss 数据", 18, 32);
        return;
      }
      const keys = [
        { key: "loss", color: "#2563eb" },
        { key: "loss_ce", color: "#0f766e" },
        { key: "loss_dice", color: "#b45309" }
      ];
      const values = [];
      points.forEach(function (point) {
        keys.forEach(function (entry) {
          const value = Number(point[entry.key]);
          if (Number.isFinite(value)) values.push(value);
        });
      });
      const minValue = Math.min.apply(null, values);
      const maxValue = Math.max.apply(null, values);
      const yMin = minValue === maxValue ? minValue - 1 : minValue;
      const yMax = minValue === maxValue ? maxValue + 1 : maxValue;
      const padding = { left: 44, right: 16, top: 18, bottom: 34 };
      const chartWidth = width - padding.left - padding.right;
      const chartHeight = height - padding.top - padding.bottom;
      const xMin = Number(points[0].iteration);
      const xMax = Number(points[points.length - 1].iteration);
      const xScale = function (iteration) {
        if (xMax === xMin) return padding.left + chartWidth / 2;
        return padding.left + (Number(iteration) - xMin) / (xMax - xMin) * chartWidth;
      };
      const yScale = function (value) {
        return padding.top + (yMax - Number(value)) / (yMax - yMin) * chartHeight;
      };
      context.strokeStyle = "#d7dfeb";
      context.lineWidth = 1;
      context.beginPath();
      context.moveTo(padding.left, padding.top);
      context.lineTo(padding.left, padding.top + chartHeight);
      context.lineTo(padding.left + chartWidth, padding.top + chartHeight);
      context.stroke();
      keys.forEach(function (entry) {
        const linePoints = points.filter(function (point) {
          return Number.isFinite(Number(point[entry.key]));
        });
        if (!linePoints.length) return;
        context.strokeStyle = entry.color;
        context.lineWidth = 2;
        context.beginPath();
        linePoints.forEach(function (point, index) {
          const x = xScale(point.iteration);
          const y = yScale(point[entry.key]);
          if (index === 0) context.moveTo(x, y);
          else context.lineTo(x, y);
        });
        context.stroke();
      });
      context.fillStyle = "#657085";
      context.font = "12px Segoe UI, Arial";
      context.fillText(String(xMin), padding.left, height - 12);
      context.fillText(String(xMax), padding.left + chartWidth - 38, height - 12);
      context.fillText(yMax.toFixed(3), 8, padding.top + 6);
      context.fillText(yMin.toFixed(3), 8, padding.top + chartHeight);
    }

    function renderCsvPreview() {
      const input = document.getElementById("csv-input");
      const target = document.getElementById("preview-table");
      if (!input || !target) return;
      const lines = input.value.split(/\\r?\\n/).map(function (line) {
        return line.trim();
      }).filter(Boolean);
      if (lines.length < 2) {
        target.innerHTML = '<div class="empty compact">至少需要表头和一行数据</div>';
        setToolMessage("CSV 内容不足");
        return;
      }
      const headers = parseCsvLine(lines[0]);
      const rows = lines.slice(1).map(parseCsvLine);
      const head = headers.map(function (header) {
        return "<th>" + escapeHtml(header) + "</th>";
      }).join("");
      const body = rows.map(function (row) {
        return "<tr>" + headers.map(function (_, index) {
          return "<td>" + escapeHtml(row[index] || "") + "</td>";
        }).join("") + "</tr>";
      }).join("");
      target.innerHTML = "<table><thead><tr>" + head + "</tr></thead><tbody>" + body + "</tbody></table>";
      setToolMessage("已预览 " + rows.length + " 行 CSV");
    }

    function parseCsvLine(line) {
      const cells = [];
      let current = "";
      let quoted = false;
      for (let index = 0; index < line.length; index += 1) {
        const char = line[index];
        const next = line[index + 1];
        if (char === '"' && quoted && next === '"') {
          current += '"';
          index += 1;
        } else if (char === '"') {
          quoted = !quoted;
        } else if (char === "," && !quoted) {
          cells.push(current.trim());
          current = "";
        } else {
          current += char;
        }
      }
      cells.push(current.trim());
      return cells;
    }

    function escapeHtml(value) {
      return String(value).replace(/[&<>"']/g, function (char) {
        return {
          "&": "&amp;",
          "<": "&lt;",
          ">": "&gt;",
          '"': "&quot;",
          "'": "&#39;"
        }[char];
      });
    }

    function setToolMessage(message) {
      const output = document.getElementById("tool-message");
      if (output) output.textContent = message;
    }

    function setJobState(message) {
      const output = document.getElementById("job-state");
      if (output) output.textContent = message;
    }

    function setupExecutionMonitorControls() {
      const monitorSelect = document.getElementById("monitor-job-select");
      if (monitorSelect) {
        monitorSelect.addEventListener("change", function () {
          refreshJobStatus(selectedMonitorJob());
          const autoRefresh = document.getElementById("monitor-auto-refresh");
          if (autoRefresh && autoRefresh.checked) startJobStatusPolling(selectedMonitorJob());
        });
      }
      const autoRefresh = document.getElementById("monitor-auto-refresh");
      if (autoRefresh) {
        autoRefresh.addEventListener("change", function () {
          if (autoRefresh.checked) startJobStatusPolling(selectedMonitorJob());
          else stopJobStatusPolling();
        });
      }
      const executionRunFilter = document.getElementById("execution-run-filter");
      if (executionRunFilter) executionRunFilter.addEventListener("input", filterExecutionRuns);
      const executionRunStatus = document.getElementById("execution-run-status-filter");
      if (executionRunStatus) executionRunStatus.addEventListener("change", filterExecutionRuns);
      document.querySelectorAll("[data-execution-run-row]").forEach(function (row) {
        row.addEventListener("click", function () { selectExecutionRunRow(row); });
        row.addEventListener("keydown", function (event) {
          if (event.key === "Enter" || event.key === " ") {
            event.preventDefault();
            selectExecutionRunRow(row);
          }
        });
      });
      loadExecutionHistory();
      filterExecutionRuns();
      renderExecutionMetrics();
      startJobStatusPolling(selectedMonitorJob());
    }

    document.addEventListener("DOMContentLoaded", function () {
      setupPaging();
      const filter = document.getElementById("model-filter");
      if (filter) filter.addEventListener("input", filterRanking);
      const diceThreshold = document.getElementById("dice-threshold");
      if (diceThreshold) diceThreshold.addEventListener("input", filterRanking);
      const hd95Threshold = document.getElementById("hd95-threshold");
      if (hd95Threshold) hd95Threshold.addEventListener("input", filterRanking);
      const rankingEvalModel = document.getElementById("ranking-eval-model");
      if (rankingEvalModel) rankingEvalModel.addEventListener("change", updateRankingEvaluationJob);
      const rankingEvalDevice = document.getElementById("ranking-eval-device");
      if (rankingEvalDevice) rankingEvalDevice.addEventListener("change", updateRankingEvaluationJob);
      updateRankingEvaluationJob();
      document.querySelectorAll("[data-sort]").forEach(function (button) {
        button.addEventListener("click", function () { sortRanking(button.dataset.sort); });
      });
      document.querySelectorAll("[data-ranking-row]").forEach(function (row) {
        row.addEventListener("click", function () { selectRankingRow(row); });
        row.addEventListener("keydown", function (event) {
          if (event.key === "Enter" || event.key === " ") {
            event.preventDefault();
            selectRankingRow(row);
          }
        });
      });
      document.querySelectorAll("[data-copy-command]").forEach(function (button) {
        button.addEventListener("click", function () { copyCommand(button); });
      });
      document.addEventListener("click", function (event) {
        const copyTarget = event.target.closest("[data-copy-text]");
        if (copyTarget) {
          copyTextValue(copyTarget);
          return;
        }
        const navTarget = event.target.closest("[data-navigate]");
        if (navTarget) {
          showPage(navTarget.dataset.navigate, { push: true });
        }
      });
      document.querySelectorAll("[data-run-job]").forEach(function (button) {
        button.addEventListener("click", function () { runBackendJob(button); });
      });
      const dataFilter = document.getElementById("data-source-filter");
      if (dataFilter) dataFilter.addEventListener("input", filterDataSources);
      const dataStatus = document.getElementById("data-status-filter");
      if (dataStatus) dataStatus.addEventListener("change", filterDataSources);
      document.querySelectorAll("[data-source-card]").forEach(function (card) {
        card.addEventListener("click", function () { selectDataSource(card); });
        card.addEventListener("keydown", function (event) {
          if (event.key === "Enter" || event.key === " ") {
            event.preventDefault();
            selectDataSource(card);
          }
        });
      });
      const commandFilter = document.getElementById("data-command-filter");
      if (commandFilter) commandFilter.addEventListener("input", filterCommands);
      const runFilter = document.getElementById("run-filter");
      if (runFilter) runFilter.addEventListener("input", filterRuns);
      const runStatusFilter = document.getElementById("run-status-filter");
      if (runStatusFilter) runStatusFilter.addEventListener("change", filterRuns);
      document.querySelectorAll("[data-run-row]").forEach(function (row) {
        row.addEventListener("click", function () { selectRunRow(row); });
      });
      const reportSearch = document.getElementById("report-search");
      if (reportSearch) reportSearch.addEventListener("input", searchReport);
      const copyReport = document.getElementById("copy-report");
      if (copyReport) {
        copyReport.addEventListener("click", function () {
          const body = document.getElementById("report-body");
          copyTextValue(copyReport, body ? body.textContent : "", "报告已复制");
        });
      }
      const trainingModel = document.getElementById("training-model");
      if (trainingModel) {
        trainingModel.addEventListener("change", function () {
          updateTrainingJobForModel();
          refreshJobStatus(selectedMonitorJob());
        });
      }
      document.querySelectorAll("#training-config-form input, #training-config-form select").forEach(function (input) {
        input.addEventListener("input", updateTrainingJobForModel);
      });
      updateTrainingJobForModel();
      const refreshTrainingStatus = document.getElementById("refresh-training-status");
      if (refreshTrainingStatus) {
        refreshTrainingStatus.addEventListener("click", function () {
          refreshJobStatus(selectedMonitorJob());
        });
      }
      setupExecutionMonitorControls();
      const preview = document.getElementById("preview-csv");
      if (preview) preview.addEventListener("click", renderCsvPreview);
      const clear = document.getElementById("clear-csv");
      if (clear) clear.addEventListener("click", function () {
        const input = document.getElementById("csv-input");
        const target = document.getElementById("preview-table");
        if (input) input.value = "";
        if (target) target.innerHTML = '<div class="empty compact">粘贴 CSV 后点击预览</div>';
        setToolMessage("CSV 已清空");
      });
      filterRanking();
      filterDataSources();
      filterCommands();
      filterRuns();
      filterExecutionRuns();
      searchReport();
    });
    """


def _css() -> str:
    return """
    :root {
      --bg: #f5f7fb;
      --surface: #ffffff;
      --surface-2: #eef3f8;
      --text: #172033;
      --muted: #657085;
      --border: #d7dfeb;
      --accent: #2563eb;
      --accent-2: #0f766e;
      --shadow: 0 18px 45px rgba(15, 23, 42, 0.08);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      width: 100%;
      background: var(--bg);
      color: var(--text);
      font-family: "Microsoft YaHei", "Segoe UI", Arial, sans-serif;
      display: grid;
      grid-template-columns: 248px 1fr;
      letter-spacing: 0;
    }
    .sidebar {
      background: #111827;
      color: white;
      padding: 24px 18px;
      min-height: 100vh;
      position: sticky;
      top: 0;
    }
    .brand { display: flex; align-items: center; gap: 12px; margin-bottom: 34px; }
    .brand-mark {
      width: 42px;
      height: 42px;
      border-radius: 8px;
      display: grid;
      place-items: center;
      background: linear-gradient(135deg, #2563eb, #0f766e);
      font-weight: 800;
    }
    .brand strong { display: block; font-size: 16px; }
    .brand span { display: block; color: #aab3c5; font-size: 12px; margin-top: 3px; }
    .page-nav { display: grid; gap: 8px; }
    .page-nav a {
      color: #dbe4f4;
      text-decoration: none;
      padding: 10px 12px;
      border-radius: 8px;
      font-size: 14px;
    }
    .page-nav a:hover, .page-nav a.active {
      background: rgba(255, 255, 255, 0.1);
      color: #ffffff;
    }
    .app {
      padding: 30px;
      width: 100%;
      max-width: none;
      min-height: 100vh;
      display: grid;
      grid-template-rows: auto minmax(0, 1fr);
      gap: 24px;
    }
    .topbar {
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 18px;
      margin-bottom: 0;
    }
    h1 { font-size: 30px; line-height: 1.2; margin: 0 0 8px; font-weight: 760; }
    h2 { font-size: 18px; margin: 0; }
    .panel-title h2 { white-space: nowrap; }
    p { color: var(--muted); margin: 0; line-height: 1.6; }
    .status {
      padding: 9px 12px;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: var(--surface);
      color: var(--accent-2);
      font-size: 13px;
      white-space: nowrap;
    }
    .page-shell {
      min-height: 0;
      height: 100%;
      display: grid;
      grid-template-rows: minmax(0, 1fr) auto;
      gap: 18px;
    }
    .page {
      min-width: 0;
      min-height: 0;
      height: 100%;
    }
    .page[hidden] { display: none !important; }
    .metric-grid {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 14px;
      margin-bottom: 18px;
    }
    .workflow-grid {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 12px;
    }
    .status-grid, .summary-grid, .health-grid, .readiness-grid, .report-material-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 12px;
      margin-bottom: 16px;
    }
    .compact-panel {
      margin-bottom: 18px;
    }
    .status-card {
      min-height: 104px;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: #fbfdff;
      padding: 14px;
      display: grid;
      align-content: center;
      gap: 7px;
    }
    .status-card span, .status-card small {
      color: var(--muted);
      font-size: 12px;
      line-height: 1.45;
    }
    .status-card strong {
      color: var(--text);
      font-size: 21px;
      line-height: 1.18;
      overflow-wrap: anywhere;
    }
    .process-panel, .readiness-board, .report-materials {
      margin-bottom: 16px;
    }
    .pipeline-strip {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 12px;
    }
    .pipeline-step {
      min-height: 112px;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: #fbfdff;
      padding: 14px;
      display: grid;
      gap: 6px;
      align-content: start;
    }
    .pipeline-step span {
      color: var(--accent-2);
      font-weight: 800;
      font-size: 12px;
    }
    .pipeline-step strong {
      font-size: 15px;
    }
    .pipeline-step small, .material-item span {
      color: var(--muted);
      line-height: 1.55;
      overflow-wrap: anywhere;
    }
    .readiness-card {
      min-height: 138px;
      align-content: start;
    }
    .material-item {
      min-height: 86px;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: #fbfdff;
      padding: 12px;
      display: grid;
      gap: 6px;
      align-content: center;
    }
    .material-item strong {
      font-size: 14px;
    }
    button, input, textarea, select {
      font: inherit;
      letter-spacing: 0;
    }
    button {
      min-height: 34px;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: var(--surface);
      color: var(--text);
      padding: 7px 11px;
      cursor: pointer;
    }
    button:hover { border-color: var(--accent); color: var(--accent); }
    input, textarea, select {
      width: 100%;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: #ffffff;
      color: var(--text);
      padding: 9px 10px;
      outline: none;
    }
    input:focus, textarea:focus, select:focus {
      border-color: var(--accent);
      box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.12);
    }
    textarea {
      min-height: 140px;
      resize: vertical;
      font: 13px/1.55 Consolas, "Courier New", monospace;
      white-space: pre;
    }
    .metric-card, .panel {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      box-shadow: var(--shadow);
    }
    .metric-card { padding: 18px; min-height: 126px; }
    .metric-card span, .metric-card small { color: var(--muted); font-size: 13px; }
    .metric-card strong {
      display: block;
      margin: 12px 0 8px;
      font-size: 26px;
      line-height: 1.1;
    }
    .step-card {
      min-height: 118px;
      padding: 14px;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: #f8fbff;
      display: flex;
      gap: 12px;
    }
    .step-card span {
      width: 28px;
      height: 28px;
      border-radius: 999px;
      display: grid;
      place-items: center;
      background: var(--accent);
      color: white;
      font-weight: 700;
      flex: 0 0 auto;
    }
    .step-card strong { display: block; margin-bottom: 6px; }
    .step-card p { font-size: 13px; }
    .panel { padding: 18px; margin-bottom: 18px; overflow: hidden; }
    .page.panel { margin-bottom: 0; }
    .page > .panel, .fill-page > .panel { margin-bottom: 0; }
    .panel-title {
      display: flex;
      justify-content: space-between;
      gap: 18px;
      align-items: baseline;
      margin-bottom: 14px;
    }
    .tool-grid {
      display: grid;
      grid-template-columns: minmax(0, 1.08fr) minmax(320px, 0.92fr);
      gap: 16px;
      align-items: start;
    }
    .tool-block {
      border: 1px solid var(--border);
      border-radius: 8px;
      background: #fbfdff;
      padding: 14px;
      min-width: 0;
    }
    .block-title {
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 12px;
    }
    .block-title span, .result-count {
      color: var(--muted);
      font-size: 12px;
      white-space: nowrap;
    }
    .command-list {
      display: grid;
      gap: 10px;
    }
    .command-row {
      display: grid;
      grid-template-columns: minmax(0, 1fr) auto;
      gap: 12px;
      align-items: center;
      padding: 10px;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: #ffffff;
    }
    .command-row strong {
      display: block;
      margin-bottom: 5px;
      font-size: 13px;
    }
    .command-row code {
      display: block;
      color: #334155;
      font: 12px/1.55 Consolas, "Courier New", monospace;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .tool-actions {
      display: flex;
      gap: 10px;
      margin: 10px 0;
    }
    .tool-actions button:first-child, .command-row button:hover, .sort-group button.active {
      background: var(--accent);
      border-color: var(--accent);
      color: #ffffff;
    }
    .section-toolbar {
      display: grid;
      grid-template-columns: minmax(220px, 1fr) auto auto;
      gap: 12px;
      align-items: end;
      margin-bottom: 14px;
      padding: 12px;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: #fbfdff;
    }
    .toolbar-actions, .detail-actions {
      display: flex;
      gap: 8px;
      align-items: center;
      flex-wrap: wrap;
    }
    .compact-filter {
      min-width: 150px;
    }
    .data-workspace {
      display: grid;
      grid-template-columns: minmax(0, 1fr) minmax(280px, 0.34fr);
      gap: 14px;
      align-items: start;
    }
    .source-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
      gap: 14px;
      margin-bottom: 16px;
    }
    .source-card {
      min-width: 0;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: #fbfdff;
      padding: 16px;
      cursor: pointer;
      transition: border-color 0.16s ease, box-shadow 0.16s ease, background 0.16s ease;
    }
    .source-card:hover, .source-card.selected-card {
      border-color: var(--accent);
      background: #f8fbff;
      box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.08);
    }
    .source-card span {
      display: block;
      color: var(--muted);
      font-size: 12px;
      margin-bottom: 5px;
    }
    .source-card strong {
      display: block;
      font-size: 18px;
      margin-bottom: 10px;
    }
    .source-card dl {
      display: grid;
      gap: 10px;
      margin: 14px 0;
    }
    .source-card dl div {
      display: grid;
      grid-template-columns: 46px minmax(0, 1fr);
      gap: 10px;
    }
    .source-card dt {
      color: var(--muted);
      font-size: 12px;
    }
    .source-card dd {
      margin: 0;
      line-height: 1.5;
      color: var(--text);
    }
    .source-card ul {
      margin: 0;
      padding-left: 18px;
      color: #334155;
      font-size: 13px;
      line-height: 1.7;
      word-break: break-word;
    }
    .source-commands {
      display: grid;
      gap: 10px;
    }
    .detail-panel {
      min-width: 0;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: #fbfdff;
      padding: 14px;
      display: grid;
      gap: 10px;
    }
    .compact-detail {
      margin-bottom: 14px;
    }
    .detail-kicker {
      color: var(--accent-2);
      font-size: 12px;
      font-weight: 700;
    }
    .detail-panel h3 {
      margin: 0;
      font-size: 17px;
      line-height: 1.3;
      overflow-wrap: anywhere;
    }
    .detail-list {
      display: grid;
      gap: 8px;
      margin: 0;
    }
    .detail-list div {
      display: grid;
      grid-template-columns: 72px minmax(0, 1fr);
      gap: 10px;
    }
    .detail-list dt {
      color: var(--muted);
      font-size: 12px;
    }
    .detail-list dd {
      margin: 0;
      white-space: pre-wrap;
      overflow-wrap: anywhere;
    }
    .execution-panel {
      margin-top: 16px;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: #fbfdff;
      padding: 14px;
    }
    #page-execution .execution-panel {
      margin-top: 0;
    }
    .execution-layout {
      display: grid;
      grid-template-columns: minmax(0, 1.15fr) minmax(340px, 0.85fr);
      gap: 16px;
      align-items: start;
    }
    .execution-monitor-grid {
      grid-template-columns: minmax(260px, 0.95fr) minmax(260px, 1fr) minmax(280px, 1.1fr);
      grid-auto-flow: dense;
    }
    .execution-monitor-grid .execution-panel {
      grid-row: span 2;
    }
    .monitor-panel {
      border: 1px solid var(--border);
      border-radius: 8px;
      background: #fbfdff;
      padding: 14px;
      min-width: 0;
    }
    .monitor-card-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 10px;
      margin-bottom: 12px;
    }
    .monitor-card {
      min-height: 78px;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: #ffffff;
      padding: 10px;
      display: grid;
      align-content: center;
      gap: 6px;
    }
    .monitor-card span {
      color: var(--muted);
      font-size: 12px;
    }
    .monitor-card strong {
      color: var(--text);
      font-size: 20px;
      line-height: 1.15;
      overflow-wrap: anywhere;
    }
    .progress-track {
      height: 10px;
      border-radius: 999px;
      overflow: hidden;
      background: #dbe4f0;
      border: 1px solid var(--border);
    }
    .progress-fill {
      width: 0%;
      height: 100%;
      background: linear-gradient(90deg, #2563eb, #0f766e);
      transition: width 0.25s ease;
    }
    .progress-label, .process-list, .checkpoint-list, .chart-legend {
      color: var(--muted);
      font-size: 12px;
      line-height: 1.55;
      overflow-wrap: anywhere;
    }
    .progress-label {
      margin-top: 8px;
    }
    .chart-panel {
      grid-column: span 2;
    }
    #loss-chart {
      display: block;
      width: 100%;
      height: 260px;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: #ffffff;
    }
    .checkpoint-list {
      display: grid;
      gap: 8px;
    }
    .checkpoint-item {
      border: 1px solid var(--border);
      border-radius: 8px;
      background: #ffffff;
      padding: 9px 10px;
    }
    .checkpoint-item strong {
      display: block;
      color: var(--text);
      margin-bottom: 4px;
      overflow-wrap: anywhere;
    }
    .log-panel {
      grid-column: span 2;
    }
    .execution-run-history, .execution-history {
      grid-column: span 2;
    }
    .execution-metrics-panel {
      grid-column: span 1;
    }
    .execution-history-list {
      display: grid;
      gap: 8px;
      max-height: 220px;
      overflow-y: auto;
      margin-bottom: 10px;
    }
    .execution-history-item {
      width: 100%;
      display: grid;
      justify-items: start;
      gap: 4px;
      text-align: left;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: #ffffff;
      padding: 10px 12px;
    }
    .execution-history-item span {
      color: var(--muted);
      font-size: 12px;
    }
    .execution-history-item.selected-history {
      border-color: var(--accent);
      box-shadow: inset 3px 0 0 var(--accent);
    }
    .history-output {
      max-height: 180px;
      overflow: auto;
      white-space: pre-wrap;
      overflow-wrap: anywhere;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: #ffffff;
      padding: 10px;
      margin: 10px 0 0;
      color: #334155;
      font: 12px/1.5 Consolas, "Courier New", monospace;
    }
    .error-output {
      border-color: #fecaca;
      color: #991b1b;
      background: #fff7f7;
    }
    .training-feedback {
      border: 1px solid var(--border);
      border-radius: 8px;
      background: #fbfdff;
      padding: 14px;
      min-width: 0;
    }
    .feedback-actions {
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
      align-items: end;
      margin-bottom: 10px;
    }
    .inline-control, .toggle-control {
      display: grid;
      gap: 6px;
      color: var(--muted);
      font-size: 12px;
    }
    .inline-control select {
      min-width: 190px;
    }
    .toggle-control {
      grid-auto-flow: column;
      align-items: center;
      align-content: center;
      min-height: 38px;
      padding: 8px 10px;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: #ffffff;
    }
    .training-form {
      display: grid;
      gap: 14px;
      margin-bottom: 12px;
    }
    .form-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 12px;
    }
    #training-config-form .form-grid .form-field:nth-child(-n + 2) {
      grid-column: 1 / -1;
    }
    .form-field {
      display: grid;
      gap: 6px;
      min-width: 0;
    }
    .form-field span {
      color: var(--muted);
      font-size: 12px;
    }
    .execution-summary {
      border: 1px solid var(--border);
      border-radius: 8px;
      background: #ffffff;
      color: #334155;
      padding: 10px 12px;
      font-size: 13px;
      line-height: 1.55;
    }
    .run-actions {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 10px;
    }
    .run-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 10px;
      margin-bottom: 10px;
    }
    .run-button {
      min-height: 72px;
      display: grid;
      justify-items: start;
      align-content: center;
      gap: 5px;
      text-align: left;
      background: #ffffff;
    }
    .run-button strong {
      font-size: 13px;
    }
    .run-button span {
      color: var(--muted);
      font-size: 12px;
      line-height: 1.45;
    }
    .run-button:hover, .run-button.active {
      border-color: var(--accent);
      color: var(--accent);
    }
    .primary-run {
      background: var(--accent);
      border-color: var(--accent);
      color: #ffffff;
    }
    .primary-run span {
      color: rgba(255, 255, 255, 0.84);
    }
    .primary-run:hover {
      background: #1d4ed8;
      color: #ffffff;
    }
    .run-button:disabled {
      cursor: wait;
      opacity: 0.64;
    }
    .run-hint {
      font-size: 12px;
      margin-bottom: 10px;
    }
    .run-hint code {
      color: #334155;
      font: 12px/1.5 Consolas, "Courier New", monospace;
    }
    .job-output {
      max-height: 300px;
      overflow-wrap: anywhere;
      word-break: break-word;
    }
    .ranking-eval-panel {
      margin-bottom: 14px;
    }
    .ranking-eval-grid {
      display: grid;
      grid-template-columns: minmax(220px, 1fr) minmax(120px, 160px) minmax(220px, 0.55fr);
      gap: 12px;
      align-items: end;
    }
    .ranking-eval-button {
      min-height: 58px;
    }
    .ranking-eval-panel .job-output {
      max-height: 180px;
      margin: 0;
    }
    .ranking-toolbar {
      display: grid;
      grid-template-columns: minmax(220px, 1fr) minmax(120px, 0.32fr) minmax(120px, 0.32fr) auto auto;
      align-items: end;
      gap: 12px;
      margin-bottom: 14px;
      padding: 12px;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: #fbfdff;
    }
    .filter-field span, .sort-group span {
      display: block;
      margin-bottom: 6px;
      color: var(--muted);
      font-size: 12px;
    }
    .sort-group {
      display: flex;
      gap: 7px;
      align-items: end;
    }
    .sort-group span {
      align-self: center;
      margin: 0 2px 0 0;
    }
    .table-wrap {
      width: 100%;
      overflow-x: auto;
    }
    .two-column {
      display: grid;
      grid-template-columns: minmax(0, 1.1fr) minmax(0, 0.9fr);
      gap: 18px;
      align-items: stretch;
    }
    .two-column.fill-page {
      height: 100%;
      min-height: min(680px, calc(100vh - 190px));
    }
    .two-column.fill-page .panel {
      height: 100%;
    }
    table { width: 100%; border-collapse: collapse; font-size: 14px; }
    th, td {
      padding: 11px 10px;
      border-bottom: 1px solid var(--border);
      text-align: left;
      white-space: nowrap;
    }
    th { color: var(--muted); font-size: 12px; text-transform: uppercase; background: var(--surface-2); }
    tbody tr:hover { background: #f8fbff; }
    tbody tr.selected-row {
      background: #eff6ff;
      box-shadow: inset 3px 0 0 var(--accent);
    }
    [data-ranking-row], [data-run-row], [data-execution-run-row] {
      cursor: pointer;
    }
    pre {
      margin: 0;
      white-space: pre-wrap;
      background: #0f172a;
      color: #e5edf8;
      padding: 14px;
      border-radius: 8px;
      font: 13px/1.6 Consolas, "Courier New", monospace;
      max-height: 360px;
      overflow: auto;
    }
    #report-body[data-search-hit="true"] {
      box-shadow: 0 0 0 3px rgba(15, 118, 110, 0.22);
    }
    #report-body[data-search-hit="false"] {
      box-shadow: 0 0 0 3px rgba(180, 83, 9, 0.22);
    }
    .empty {
      color: var(--muted);
      padding: 28px;
      border: 1px dashed var(--border);
      border-radius: 8px;
      text-align: center;
    }
    .empty.compact { padding: 16px; }
    .preview-table {
      overflow: auto;
      max-height: 260px;
    }
    .page-controls {
      display: grid;
      grid-template-columns: auto minmax(180px, 1fr) auto;
      align-items: center;
      gap: 14px;
      padding: 14px 16px;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: rgba(255, 255, 255, 0.76);
      box-shadow: var(--shadow);
    }
    .page-controls > div {
      display: grid;
      gap: 7px;
      justify-items: center;
    }
    .page-controls strong {
      font-size: 14px;
    }
    .page-dots {
      display: flex;
      flex-wrap: wrap;
      gap: 7px;
      justify-content: center;
    }
    .page-dot {
      width: 9px;
      height: 9px;
      min-height: 9px;
      border-radius: 999px;
      padding: 0;
      border-color: #a8b6ca;
      background: #d8e1ee;
    }
    .page-dot.active {
      width: 24px;
      background: var(--accent);
      border-color: var(--accent);
    }
    .page-controls button:disabled {
      cursor: not-allowed;
      opacity: 0.45;
    }
    @media (max-width: 920px) {
      body { grid-template-columns: 1fr; }
      .sidebar {
        position: relative;
        min-height: auto;
        padding: 12px 14px;
      }
      .brand { margin-bottom: 10px; }
      .brand-mark { width: 34px; height: 34px; }
      .brand strong { font-size: 14px; }
      .page-nav { grid-template-columns: repeat(auto-fit, minmax(76px, 1fr)); }
      .page-nav a {
        padding: 8px 4px;
        text-align: center;
        font-size: 12px;
        white-space: nowrap;
      }
      .metric-grid, .workflow-grid, .tool-grid, .ranking-toolbar, .ranking-eval-grid, .two-column, .page-controls, .source-grid, .run-grid, .run-actions, .form-grid, .execution-layout, .pipeline-strip, .status-grid, .summary-grid, .health-grid, .readiness-grid, .report-material-grid, .section-toolbar, .data-workspace { grid-template-columns: 1fr; }
      .topbar { flex-direction: column; }
      .app {
        padding: 18px;
        min-height: calc(100vh - 102px);
        gap: 14px;
      }
      h1 { font-size: 25px; }
      .page-shell { min-height: calc(100vh - 230px); }
      .two-column.fill-page { min-height: calc(100vh - 320px); }
      .chart-panel, .log-panel { grid-column: auto; }
      .monitor-card-grid { grid-template-columns: 1fr; }
      .sort-group { flex-wrap: wrap; }
      .command-row { grid-template-columns: 1fr; }
      .command-row code { white-space: normal; word-break: break-word; }
    }
    """
