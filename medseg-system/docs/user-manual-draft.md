# 医学图像分割实验管理与评估软件 V1.0 使用说明书草稿

## 1. 软件概述

医学图像分割实验管理与评估软件 V1.0 用于辅助完成医学图像分割实验中的项目配置、数据清单生成、数据集划分、模型训练管理、预测结果评估、模型对比、实验日志记录、报告导出和本地工作台展示。软件采用命令行和分页式本地 HTML 工作台结合的方式运行，适合算法实验过程管理、训练状态监控和评估结果归档。

## 2. 运行环境

- 操作系统：Windows 10/11
- 运行语言：Python 3.10 及以上版本
- 基础评估依赖：无
- 模型训练依赖：按训练任务需要配置 PyTorch、CUDA 或 CPU 运行环境

## 3. 一键演示

初次查看软件时，可以直接生成完整演示工作区：

```powershell
python -m vit_medseg_lab.cli demo --output-dir work/demo
```

执行后会在 `work/demo` 下生成示例图像、标注、两个模型预测结果、数据清单、训练/验证划分、数据校验报告、批量评估结果、模型排行、实验报告、项目摘要、本地 HTML 工作台和 `操作指南.md`。打开 `work/demo/dashboard.html` 即可查看分页式完整操作效果，页面支持模型筛选、指标排序、命令复制和 CSV 预览。

建议截图：命令执行窗口、`work/demo` 文件列表、`dashboard.html` 首页和 `操作指南.md` 内容。

## 4. 目录准备

准备预测结果目录和人工标注目录，两个目录中的文件名应使用相同病例编号。例如：

```text
examples/
  predictions/
    case_001.txt
    case_002.txt
  masks/
    case_001.txt
    case_002.txt
```

文本掩码文件中每一行表示一行像素，前景区域为 1，背景区域为 0。

## 5. 创建实验配置

在项目根目录执行：

```powershell
python -m vit_medseg_lab.cli init --output work/config.json --project-name "医学图像分割实验管理与评估软件"
```

执行后生成 `work/config.json`，其中包含项目名称、版本号、模型名称、随机种子和默认目录配置。

建议截图：命令执行窗口和生成的 `config.json` 文件内容。

## 6. 生成数据清单和划分

在图像目录和标注目录准备完成后执行：

```powershell
python -m vit_medseg_lab.cli manifest --images examples/images --masks examples/masks --output work/manifest.json --split-output work/split.json --train-ratio 0.8
```

执行后生成病例清单文件和训练/验证划分文件。软件会检查图像与标注是否按病例编号匹配。

建议截图：命令执行窗口、`manifest.json` 和 `split.json` 文件内容。

## 7. 模型训练管理

如果需要在网页内启动训练任务和查看训练状态，先生成工作区并启动本地训练服务：

```powershell
python -m vit_medseg_lab.cli demo --output-dir work
python -m vit_medseg_lab.cli serve --directory work --port 8765
```

浏览器访问 `http://127.0.0.1:8765/dashboard.html#execution`，进入“模型训练”页面。页面可以配置模型、数据集、设备、训练切片上限、Epoch、Batch size、学习率、随机种子、权重保存间隔和进度反馈间隔。

建议先点击“生成命令/预检”，确认数据路径、模型权重和训练环境正常后，再点击“开始后台训练”。训练启动后，页面会显示运行状态、PID、迭代进度、最新 loss、预计剩余时间、GPU 资源、loss 曲线、权重文件和错误日志。

建议截图：模型训练页面、训练配置区域、训练状态区域和训练反馈日志。

## 8. 评估分割结果

评估前可以先执行数据校验：

```powershell
python -m vit_medseg_lab.cli validate --predictions examples/predictions --masks examples/masks --output work/validation.txt
```

执行以下命令计算分割指标：

```powershell
python -m vit_medseg_lab.cli evaluate --predictions examples/predictions --masks examples/masks --output work/metrics.csv
```

软件会逐病例读取预测掩码和人工标注掩码，计算 Dice、IoU 和 HD95，并在 CSV 文件末尾追加平均值。

建议截图：命令执行窗口和 `metrics.csv` 文件内容。

## 9. 批量评估和结果对比

如果需要比较多个模型，将不同模型的预测结果分别放入独立子目录，然后执行：

```powershell
python -m vit_medseg_lab.cli batch-evaluate --predictions-root work/multi_predictions --masks examples/masks --output-dir work/metrics --summary work/batch_summary.csv
python -m vit_medseg_lab.cli compare --metrics work/metrics/eca_transunet_metrics.csv work/metrics/baseline_unet_metrics.csv --output work/comparison.csv
```

执行后可得到每个模型的指标文件和模型排序对比表。

建议截图：批量评估命令、`batch_summary.csv` 和 `comparison.csv` 文件内容。

## 10. 记录实验日志

执行以下命令登记一次实验运行：

```powershell
python -m vit_medseg_lab.cli log --log-file work/runs.jsonl --run-id demo-001 --project-name "医学图像分割实验管理与评估软件" --model-name eca_transunet --dataset-name Demo --metrics-path work/metrics/eca_transunet_metrics.csv --report-path work/report.md
```

日志文件用于记录实验编号、模型名称、数据集名称、指标文件和报告文件路径。

## 11. 生成实验报告

执行以下命令生成 Markdown 报告：

```powershell
python -m vit_medseg_lab.cli report --metrics work/metrics.csv --output work/report.md --title "医学图像分割评估报告"
```

报告包含实验摘要、模型名称、数据集名称和分割评估指标表格。

建议截图：命令执行窗口和 `report.md` 文件内容。

## 12. 导出项目摘要

执行以下命令导出 JSON 摘要：

```powershell
python -m vit_medseg_lab.cli export-summary --project-name "医学图像分割实验管理与评估软件" --log-file work/runs.jsonl --comparison work/metrics/eca_transunet_metrics.csv work/metrics/baseline_unet_metrics.csv --output work/project_summary.json
```

项目摘要包含运行次数统计和模型对比结果。

## 13. 生成本地可视化工作台

执行以下命令生成 HTML 仪表盘：

```powershell
python -m vit_medseg_lab.cli dashboard --output work/dashboard.html --comparison work/comparison.csv --batch-summary work/batch_summary.csv --log-file work/runs.jsonl --validation work/validation.txt --report work/report.md --summary work/project_summary.json
```

生成后使用浏览器打开 `work/dashboard.html`，页面会展示训练状态、数据资源、模型排行、实验记录、数据校验、训练产物和报告归档。

仪表盘中的主要页面如下：

- 概览：展示训练监控、训练进度、权重文件、评估状态和操作流程。
- 操作台：点击命令右侧的“复制”按钮，可复制一键演示、数据校验、批量评估、模型对比和生成仪表盘命令；也可粘贴 `comparison.csv` 内容并预览表格。
- 数据管理：查看公开训练数据、公开评估数据、预处理数据和预训练权重状态，并复制数据检查命令。
- 模型训练：配置训练参数，启动训练任务，查看训练进度、GPU 资源、loss 曲线、权重文件和执行日志。
- 模型排行：在筛选框输入模型名称，可以快速定位模型；点击 Dice、IoU、HD95 按钮，可以按对应指标重新排序。
- 实验记录：集中查看实验日志和数据校验结果。
- 报告归档：查看自动生成的 Markdown 实验报告和训练产物归档。

建议截图：仪表盘首页完整界面。

## 14. 常见问题

### 14.1 病例无法匹配

检查预测文件和标注文件是否使用相同病例编号。例如 `case_001.txt` 需要同时存在于预测目录和标注目录。

### 14.2 掩码读取失败

检查文本掩码是否只包含数字 0 和 1，且每一行宽度一致。软件支持空格或英文逗号分隔。

### 14.3 指标结果异常

检查预测掩码和标注掩码的尺寸是否一致。若尺寸不一致，软件会终止评估并提示错误。

### 14.4 训练无法启动

先执行模型训练页中的“生成命令/预检”，检查训练数据目录、模型权重路径、Python 环境和设备选项是否正确。若已经有后台训练任务运行，系统会阻止重复启动新的训练任务。
