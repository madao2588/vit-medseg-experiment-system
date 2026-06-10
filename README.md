# 医学图像分割实验系统

本仓库包含医学图像分割实验管理系统，以及与 ViT/TransUNet 风格医学图像分割实验相关的代码、配置、脚本和说明文档。

## 目录结构

```text
medseg-system/
  医学图像分割实验管理与评估系统。
  支持数据清单生成、数据校验、指标评估、实验日志、模型排行、
  报告导出、本地网页工作台和训练任务管理。

transunet-experiment/
  ViT/TransUNet 风格医学图像分割实验工作区。
  包含配置、训练与评估脚本、网络结构封装、数据重建说明、
  测试和第三方边界说明。

third-party/TransUNet-official-reference/
  第三方 TransUNet 参考代码。
  该目录用于对照和恢复说明，不作为本项目原创代码主张。

demo/dashboard.html
  已生成的本地网页工作台静态示例。
  可直接查看系统界面、模型排行、实验记录和报告归档页。

experiment-runs/
  改进实验的脱敏结果归档。
  包含 Official Synapse 上的 TransUNet、ECA-TransUNet 和 V-Net baseline
  评估指标 JSON 与训练摘要。
```

## 快速开始

运行本地实验管理系统：

```powershell
cd medseg-system
python -m unittest discover -s tests
python -m vit_medseg_lab.cli demo --output-dir work
python -m vit_medseg_lab.cli serve --directory work --port 8765
```

然后在浏览器打开：

```text
http://127.0.0.1:8765/dashboard.html
```

如果只想查看已经生成好的界面示例，也可以直接打开：

```text
demo/dashboard.html
```

运行实验工作区基础检查：

```powershell
cd transunet-experiment
python -m unittest discover -s tests
```

## 已归档实验结果

`experiment-runs/` 保存了本地改进实验的轻量结果材料。指标文件保留 Dice、IoU、HD95、逐类结果和逐病例结果；训练摘要保留最终迭代、损失、训练时长和检查点信息。

| 实验 | 模型 | 数据集 | Mean Dice | Mean IoU | Mean HD95 |
| --- | --- | --- | ---: | ---: | ---: |
| `official_synapse_cuda_full` | TransUNet R50-ViT-B_16 | OfficialSynapse | 0.4090 | 0.2571 | 17.21 |
| `transunet_eca_official_synapse_configured` | ECA-TransUNet_R50 | OfficialSynapse | 0.2382 | 0.1352 | 44.56 |
| `vnet_baseline_official_synapse_configured` | V-Net baseline | OfficialSynapse | 0.3593 | 0.2190 | 59.37 |

这些结果文件已经去掉本机绝对路径。模型权重、公开数据集、TensorBoard 事件文件、虚拟环境和原始大日志没有放入 Git。

## 注意事项

- 大型数据集、模型权重、虚拟环境、日志和训练输出没有放入 Git。
- 公开数据集、预训练权重、深度学习框架和外部模型算法仍受各自许可协议和使用条款约束。
- 本仓库代码重点覆盖实验组织、数据准备、训练任务管理、指标评估、模型对比和报告归档。
- `third-party/` 目录仅作参考和对照，使用前应自行核对对应上游许可证。
