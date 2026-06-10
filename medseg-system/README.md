# 医学图像分割实验管理与评估软件 V1.0

本软件用于医学图像分割实验过程管理，覆盖项目配置、数据清单生成、训练任务管理、预测结果评估、多模型对比、实验日志记录、报告导出和本地可视化工作台。系统采用命令行与本地浏览器页面结合的方式运行，核心评估能力基于 Python 标准库实现。

## 功能

- 生成图像与标注掩码的病例清单，支持 `.png`、`.txt`、`.nii.gz` 等常见文件命名。
- 按固定随机种子生成可复现实验划分。
- 校验预测目录和标注目录的病例匹配、掩码格式和尺寸。
- 读取文本格式二值分割掩码，计算 Dice、IoU、HD95 指标。
- 批量评估多个模型预测目录，并生成模型对比表。
- 记录实验运行日志，导出项目摘要 JSON。
- 根据指标 CSV 生成 Markdown 实验报告。
- 生成本地 HTML 工作台，展示概览、操作台、数据管理、模型训练、模型排行、实验记录和报告归档。
- 提供本地训练服务，可在网页内执行数据检查、训练预检、后台训练、训练监控和模型评估。
- 保存和读取实验配置 JSON。

## 目录

```text
vit_medseg_lab/
  cli.py              命令行入口
  batch.py            多模型批量评估
  compare.py          指标对比与排序
  config.py           实验配置读写
  dashboard.py        本地 HTML 工作台
  dataset.py          数据清单与划分
  evaluation.py       批量评估与 CSV 导出
  evaluation_jobs.py  模型评估任务归档
  experiment_log.py   实验运行日志
  exporters.py        摘要导出
  metrics.py          分割指标计算
  reports.py          Markdown 报告生成
  server.py           本地训练服务
  training_artifacts.py 训练产物发现
  validators.py       输入数据校验
tests/                行为测试
docs/                 使用说明和设计说明
examples/             示例输入文件
```

## 快速运行

生成完整示例工作区：

```powershell
python -m vit_medseg_lab.cli demo --output-dir work/demo
```

生成后打开 `work/demo/dashboard.html`，即可查看分页式本地工作台。左侧导航可切换概览、操作台、数据管理、模型训练、模型排行、实验记录和报告归档；页面支持模型筛选、指标排序、命令复制和 CSV 预览。

常用命令：

```powershell
python -m unittest discover -s tests
python -m vit_medseg_lab.cli init --output work/config.json --project-name "医学图像分割实验管理与评估软件"
python -m vit_medseg_lab.cli validate --predictions examples/predictions --masks examples/masks --output work/validation.txt
python -m vit_medseg_lab.cli evaluate --predictions examples/predictions --masks examples/masks --output work/metrics.csv
python -m vit_medseg_lab.cli report --metrics work/metrics.csv --output work/report.md --title "分割评估报告"
```

批量评估多个模型预测目录：

```powershell
python -m vit_medseg_lab.cli batch-evaluate --predictions-root work/multi_predictions --masks examples/masks --output-dir work/metrics --summary work/batch_summary.csv
python -m vit_medseg_lab.cli compare --metrics work/metrics/model_a_metrics.csv work/metrics/model_b_metrics.csv --output work/comparison.csv
python -m vit_medseg_lab.cli export-summary --project-name "医学图像分割实验管理与评估软件" --log-file work/runs.jsonl --output work/project_summary.json
python -m vit_medseg_lab.cli dashboard --output work/dashboard.html --comparison work/comparison.csv --batch-summary work/batch_summary.csv --log-file work/runs.jsonl --validation work/validation.txt --report work/report.md --summary work/project_summary.json
```

生成后可直接用浏览器打开 `work/dashboard.html`。

## 模型训练

如需使用网页中的训练管理和监控功能，使用本地训练服务启动：

```powershell
python -m vit_medseg_lab.cli demo --output-dir work
python -m vit_medseg_lab.cli serve --directory work --port 8765
```

然后访问 `http://127.0.0.1:8765/dashboard.html#execution`。模型训练页可以完成：

- 检查训练数据目录和数据列表。
- 检查训练环境和模型权重路径。
- 生成训练命令并进行预检。
- 按页面参数启动后台训练。
- 查看训练进度、GPU 资源、loss 曲线、权重文件和错误日志。
- 加载训练产物完成评估并归档指标。

训练按钮只会在用户点击后调用本机 `/api/run`。建议先执行“生成命令/预检”，确认参数和路径后再启动后台训练。

## 输入格式

评估命令使用文本掩码作为示例输入，每行表示一行像素，值之间可以用空格或逗号分隔：

```text
1 0 1
0,1,0
```

实际项目中可以在 `metrics.py` 外扩展医学图像格式读取器；当前示例保留标准库实现，便于独立运行和源码阅读。
