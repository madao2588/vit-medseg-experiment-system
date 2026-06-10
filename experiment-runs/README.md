# 改进实验结果归档

本目录保存本地实验运行的轻量归档材料，用于展示系统和实验的改进结果。这里不包含模型权重、公开数据集、TensorBoard 事件文件、虚拟环境或原始大日志。

## 文件结构

```text
metrics/
  official_synapse_cuda_full/final_validation_metrics.json
  transunet_eca_official_synapse_configured/transunet_eca_validation_metrics.json
  vnet_baseline_official_synapse_configured/vnet_validation_metrics.json

training-summaries/
  official_synapse_cuda_full.json
  transunet_eca_official_synapse_configured.json
  vnet_baseline_official_synapse_configured.json
```

## 指标摘要

| 实验 | 模型 | 数据集 | Mean Dice | Mean IoU | Mean HD95 | 病例数 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `official_synapse_cuda_full` | TransUNet R50-ViT-B_16 | OfficialSynapse | 0.4090 | 0.2571 | 17.21 | 12 |
| `transunet_eca_official_synapse_configured` | ECA-TransUNet_R50 | OfficialSynapse | 0.2382 | 0.1352 | 44.56 | 12 |
| `vnet_baseline_official_synapse_configured` | V-Net baseline | OfficialSynapse | 0.3593 | 0.2190 | 59.37 | 12 |

## 归档原则

- `metrics/` 下的 JSON 是脱敏后的评估结果，保留逐类和逐病例指标。
- `training-summaries/` 下的 JSON 是训练过程摘要，保留最终迭代、损失、训练时长和检查点说明。
- 检查点路径统一改写为仓库相对说明，并标注权重未随仓库包含。
- 如需复现实验，需要按 `transunet-experiment/README.md` 准备数据集、预训练权重和运行环境。
