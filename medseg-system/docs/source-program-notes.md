# 源程序结构说明

## 核心软件包

| 文件 | 说明 |
| --- | --- |
| `vit_medseg_lab/cli.py` | 命令行入口，负责分发初始化、数据清单、评估、报告、仪表盘和服务启动命令。 |
| `vit_medseg_lab/config.py` | 实验配置读写，包括项目名称、版本、随机种子和模型名称。 |
| `vit_medseg_lab/dataset.py` | 病例清单生成和训练/验证划分。 |
| `vit_medseg_lab/validators.py` | 预测目录与标注目录的一致性检查。 |
| `vit_medseg_lab/metrics.py` | Dice、IoU、HD95 等分割指标计算。 |
| `vit_medseg_lab/evaluation.py` | 单模型预测结果评估和指标 CSV 导出。 |
| `vit_medseg_lab/batch.py` | 多模型批量评估。 |
| `vit_medseg_lab/compare.py` | 指标文件排序和模型排行生成。 |
| `vit_medseg_lab/experiment_log.py` | 实验运行日志记录与读取。 |
| `vit_medseg_lab/reports.py` | Markdown 实验报告生成。 |
| `vit_medseg_lab/exporters.py` | 项目摘要 JSON 导出。 |
| `vit_medseg_lab/dashboard.py` | 本地 HTML 工作台渲染。 |
| `vit_medseg_lab/server.py` | 本地训练服务、任务执行、训练状态和监控接口。 |
| `vit_medseg_lab/training_artifacts.py` | 训练产物、进度文件和权重文件发现。 |
| `vit_medseg_lab/evaluation_jobs.py` | 训练后评估任务和指标归档。 |
| `vit_medseg_lab/demo.py` | 演示工作区生成。 |

## 测试与示例

- `tests/` 覆盖数据清单、指标计算、报告导出、仪表盘渲染、训练任务声明和命令行入口。
- `examples/` 提供文本掩码形式的最小示例数据。
- `work/demo` 可由 `python -m vit_medseg_lab.cli demo --output-dir work/demo` 重新生成，用于本地预览完整流程。

## 扩展建议

- 在 `metrics.py` 外扩展医学图像格式读取器，支持 NIfTI、DICOM 或 PNG 掩码。
- 在 `server.py` 中增加更细的训练任务权限和资源限制。
- 在 `dashboard.py` 中继续完善训练产物筛选、报告检索和导出交互。
