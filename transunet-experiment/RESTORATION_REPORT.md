# 实验复原说明

## 复原结果

已将原先只剩 `train.py` 片段的 ViT/TransUNet 医学图像分割实验恢复为一个可读、可检查、可继续补实验的工程目录。当前不启动真实训练，只恢复工程结构、入口脚本、网络模块、trainer、测试入口、配置文件、数据复建工具和许可证说明。

## 已恢复内容

- `train.py`：根据本地残留入口整理，保留 `MyDataset`、`R50-ViT-B_16`、`trainer_synapse` 和 dry-run 检查。
- `test.py`：恢复推理入口，并补上 `--dry_run`，无需安装 torch 也能检查配置和 snapshot 路径。
- `archive/original_train_2026-04.py`：本地残留训练入口原始归档。
- `networks/`：TransUNet 网络结构。
- `trainer.py`：训练循环。
- `utils.py`：DiceLoss 和单病例推理评估工具。
- `datasets/dataset_synapse.py`：Synapse 风格 `npz`/`.npy.h5` 数据读取逻辑。
- `datasets/dataset_mydataset.py`：自定义数据集配置加载器。
- `configs/mydataset.json`：`MyDataset` 与 `MSD_Heart` 配置，并记录论文证据字段。
- `scripts/create_demo_dataset.py`：缺真实 data 时生成最小 demo 数据。
- `scripts/inspect_dataset.py`：检查列表、训练切片和验证体是否匹配。
- `scripts/prepare_dataset_from_nifti.py`：从公开 NIfTI 数据生成 TransUNet `npz`/`.npy.h5`，并支持无医学依赖的 dry-run 配对/划分检查。
- `scripts/fetch_synapse_manifest.py`：抓取论文主数据集对应的 Synapse 实体清单，并生成 Synapse CLI 下载命令。
- `scripts/download_msd_heart.py`：检查或下载 MSD Task02 Heart 公开归档。
- `scripts/download_pretrained_vit.py`：下载/校验官方 R50+ViT-B_16 ImageNet21k 权重。
- `scripts/smoke_model_forward.py`：加载官方权重并对真实 prepared 切片做一次前向。
- `data_sources/`：保存论文数据源追踪、Synapse 清单和下载命令。
- `DATA_RECONSTRUCTION.md`：根据论文/PPT材料整理的数据复建说明。
- `licenses/TransUNet-LICENSE`：第三方 Apache-2.0 许可证。

## 数据复建结论

主用公开数据集在论文中保留的关键证据是：`averaged-training-images`、`averaged-training-labels`、`averaged-testing-images` 三个目录，83 例有标签数据、72 例无标签测试图像，实验划分为 66 例训练和 17 例验证，并生成 704 张前景训练切片。这些目录名已回溯到 Synapse 的 Multi-Atlas Labeling Beyond the Cranial Vault 公开数据集：训练图像 `syn10285054`，训练标签 `syn10285076`，测试图像 `syn10284975`。Synapse 清单确认 83 对训练图像/标签可按 `DETxxxx_avg` 与 `DETxxxx_avg_seg` 配对。

MSD Heart 补充实验按 Medical Segmentation Decathlon Task02 Heart 处理：20 例有效训练病例按 16/4 划分，10 例无标签测试病例仅用于归档和预测流程验证，最终生成 1087 张前景训练切片。

## 后续真实训练需要补齐

- MyDataset 原始文件下载、归档与校验仍需要 Synapse 账号/条款。
- MyDataset 文件拿到后，需要用 NIfTI 转换脚本生成 `train.txt`、`test_vol.txt`，并确认 704 张前景训练切片。
- 如需完整论文指标，还需要 GPU/CUDA 环境、正式训练轮次和训练后的 `.pth` checkpoint。
- ECA、SE、Attention Skip、Focal Loss 等改进分支代码。

## 验证范围

- 已验证工程结构完整。
- 已验证 `train.py --dry_run --dataset MyDataset` 可执行。
- 已验证 `test.py --dry_run --dataset MyDataset` 可执行。
- 已验证 demo 数据生成与数据检查脚本可执行。
- 已验证 NIfTI 转换脚本可在 dry-run 模式完成病例配对和划分。
- 已验证 Synapse REST API 可抓取论文主数据集三个目录的实体清单。
- 已验证 MSD Task02 Heart 远端归档可访问并返回 `Content-Length: 455721472`。
- 已下载 MSD Task02 Heart 归档到 `work/datasets/MSD_Heart/Task02_Heart.tar`，SHA256 为 `4277dc6dfe100142aa8060e895f6ff0f81c5b733703ea250bd294df8f820bcba`。
- 已检查 MSD Task02 Heart 归档结构：20 个 `imagesTr`、20 个 `labelsTr`、10 个 `imagesTs`，论文记录的 `la_016`、`la_024`、`la_010`、`la_026` 验证病例均存在。
- 已用真实 MSD Heart 文件名跑通 dry-run 划分：16 例训练、4 例验证、10 例无标签测试图像。
- 已完成真实 MSD Heart NIfTI 转换：生成 1087 张前景训练切片和 4 个 `.npy.h5` 验证体，`inspect_dataset.py` 状态为 `ok`。
- 已配置 Python 3.12 CPU 环境并通过 `scripts/check_environment.py`。
- 已下载官方 R50+ViT-B_16 权重到 `work/models/vit_checkpoint/imagenet21k/R50+ViT-B_16.npz`，大小 `461217452` 字节，SHA256 为 `ff009bf39bb4f9198b834cfe46aba2bfdaf730e933ab3e3c4b1edf4226eaafbe`。
- 已修复 TransUNet 官方权重加载在 Windows 上的 `.npz` 键分隔符问题。
- 已用真实 MSD Heart 切片完成 CPU 模型前向 smoke test，输出 logits shape 为 `[1, 2, 224, 224]`。
- 已验证主要 Python 文件可通过语法编译。
- 未运行完整训练、完整验证集推理或 GPU 环境验证。
