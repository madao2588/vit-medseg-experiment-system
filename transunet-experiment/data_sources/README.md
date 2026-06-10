# 论文数据源追踪

## 主用数据集：MyDataset

论文里的主用数据集目录可以回溯到 Synapse 项目 Multi-Atlas Labeling Beyond the Cranial Vault。

已确认的 Synapse 实体：

- `averaged-training-images`: `syn10285054`，83 个训练图像文件。
- `averaged-training-labels`: `syn10285076`，83 个训练标签文件。
- `averaged-testing-images`: `syn10284975`，72 个无标签测试图像文件。

这三个实体的文件名模式与论文材料一致：

- 训练图像：`DET{patient_id}_avg.nii.gz`
- 训练标签：`DET{patient_id}_avg_seg.nii.gz`
- 测试图像：`DET{patient_id}_avg.nii.gz`

重新生成 Synapse 文件清单：

```powershell
python scripts/fetch_synapse_manifest.py --output data_sources/synapse_mydataset_manifest.json --commands-output data_sources/download_mydataset_synapse.ps1
```

下载原始文件时通常需要 Synapse 账号和数据访问条款确认。生成的 `download_mydataset_synapse.ps1` 使用 Synapse CLI：

```powershell
cd outputs/vit-transunet-experiment-rebuild
$env:SYNAPSE_USERNAME="你的 Synapse 用户名或邮箱"
$env:SYNAPSE_AUTH_TOKEN="你的 Personal Access Token"
powershell -ExecutionPolicy Bypass -File data_sources/download_mydataset_synapse.ps1
```

下载后建议放入：

```text
data/MyDataset/raw/averaged-training-images
data/MyDataset/raw/averaged-training-labels
data/MyDataset/raw/averaged-testing-images
```

## GitHub 官方可下载替代数据：Official TransUNet Synapse

如果 Synapse 账号暂时无法登录，GitHub 官方 TransUNet 仓库 README 提供了预处理数据下载入口。当前已通过该入口下载并整理：

```text
archive: work/datasets/TransUNetDrive/project_TransUNet.zip
prepared: work/datasets/TransUNetDrive/prepared
```

数据规模：

| 项目 | 数量 |
| --- | ---: |
| train npz | 2211 |
| test h5 | 12 |
| classes including background | 9 |

复现下载命令：

```powershell
uvx gdown "https://drive.google.com/uc?id=1BvpY0g9mKkkhdHpAX1HqDw8iTJNbFuwq" -O work\datasets\TransUNetDrive\project_TransUNet.zip
```

当前包也提供了 PowerShell 辅助脚本：

```powershell
powershell -ExecutionPolicy Bypass -File data_sources\download_official_transunet_synapse.ps1 -Extract
```

检查整理后的数据：

```powershell
work\venvs\transunet\Scripts\python.exe outputs\vit-transunet-experiment-rebuild\scripts\inspect_dataset.py --root work\datasets\TransUNetDrive\prepared --list-dir work\datasets\TransUNetDrive\prepared\lists --json
```

执行真实单步训练 smoke test：

```powershell
work\venvs\transunet\Scripts\python.exe outputs\vit-transunet-experiment-rebuild\scripts\smoke_train_step.py --dataset-root work\datasets\TransUNetDrive\prepared --list-dir work\datasets\TransUNetDrive\prepared\lists --model-path work\models\vit_checkpoint\imagenet21k\R50+ViT-B_16.npz --num-classes 9 --device cpu --json
```

注意：这套数据是官方 TransUNet Synapse/BTCV 预处理包，可用于系统验收和接口联调；它不是论文 MyDataset 的 Cranial Vault 原始 NIfTI 数据。

## 补充数据集：MSD Task02 Heart

论文补充实验使用 Medical Segmentation Decathlon Task02 Heart。当前可用的公开归档地址：

```text
https://msd-for-monai.s3-us-west-2.amazonaws.com/Task02_Heart.tar
```

检查远端归档元数据：

```powershell
python scripts/download_msd_heart.py --check-only
```

下载归档：

```powershell
python scripts/download_msd_heart.py --output data/MSD_Heart/raw/Task02_Heart.tar
```

不解压直接检查归档结构：

```powershell
python scripts/inspect_msd_heart_archive.py --archive data/MSD_Heart/raw/Task02_Heart.tar --output data_sources/msd_heart_manifest.json --hash
```

## 转换为 TransUNet 格式

主用数据集：

```powershell
python scripts/prepare_dataset_from_nifti.py `
  --image-dir data/MyDataset/raw/averaged-training-images `
  --label-dir data/MyDataset/raw/averaged-training-labels `
  --test-image-dir data/MyDataset/raw/averaged-testing-images `
  --out-root data/MyDataset `
  --train-cases 66 `
  --seed 2026 `
  --normalization max `
  --dry-run
```

确认配对和划分无误后去掉 `--dry-run`。

当前包已提供下载后检查/转换脚本：

```powershell
powershell -ExecutionPolicy Bypass -File data_sources/prepare_mydataset_after_download.ps1
powershell -ExecutionPolicy Bypass -File data_sources/prepare_mydataset_after_download.ps1 -Convert
```

MSD Heart：

```powershell
python scripts/prepare_dataset_from_nifti.py `
  --image-dir data/MSD_Heart/raw/Task02_Heart/imagesTr `
  --label-dir data/MSD_Heart/raw/Task02_Heart/labelsTr `
  --out-root data/MSD_Heart `
  --train-cases 16 `
  --validation-case-ids la_016 la_024 la_010 la_026 `
  --seed 2026 `
  --normalization percentile `
  --dry-run
```

## 预训练模型

TransUNet R50-ViT-B_16 使用官方 ImageNet21k 权重：

```text
https://storage.googleapis.com/vit_models/imagenet21k/R50%2BViT-B_16.npz
```

当前本机已下载到：

```text
work/models/vit_checkpoint/imagenet21k/R50+ViT-B_16.npz
```

校验信息：

```text
size: 461217452 bytes
sha256: ff009bf39bb4f9198b834cfe46aba2bfdaf730e933ab3e3c4b1edf4226eaafbe
```

重新下载：

```powershell
python scripts/download_pretrained_vit.py --output ../../work/models/vit_checkpoint/imagenet21k/R50+ViT-B_16.npz
```

模型前向验收：

```powershell
python scripts/smoke_model_forward.py `
  --dataset-root ../../work/datasets/MSD_Heart/prepared `
  --list-dir ../../work/datasets/MSD_Heart/prepared/lists `
  --model-path ../../work/models/vit_checkpoint/imagenet21k/R50+ViT-B_16.npz `
  --device cpu `
  --json
```

## CUDA 环境配置

CUDA 入口已经配置，但默认不自动跑训练。当前检测到本机有 NVIDIA GeForce RTX 4060 和驱动 `591.86`，虚拟环境里已安装 `torch 2.12.0+cu126`，所以 `torch.cuda.is_available()` 为 `true`。

从工作区根目录检查状态：

```powershell
work\venvs\transunet\Scripts\python.exe outputs\vit-transunet-experiment-rebuild\scripts\check_cuda.py --json
```

从实验包目录执行安装脚本 dry-run：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\bootstrap_cuda.ps1
```

需要重新安装或修复 CUDA wheel 时，再显式执行：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\bootstrap_cuda.ps1 -Install
```

安装后可使用相同的真实 Synapse/BTCV 数据和权重，把 smoke 命令里的 `--device cpu` 改为 `--device cuda`，或在评估软件 dashboard 的数据来源页点击 CUDA 前向/单步训练按钮。
