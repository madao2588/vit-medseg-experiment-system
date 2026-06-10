# 数据复建说明

本说明只记录能从论文、答辩材料和公开页面交叉确认的内容，避免把丢失的数据目录“脑补”成未证实的实验事实。

## 1. 主用公开数据集

论文保留的信息：

- 原始数据是 NIfTI 格式。
- 有标签训练图像 83 例，有标签训练标签 83 例，无标签测试图像 72 例。
- 实验划分为 66 例训练、17 例验证；无标签测试图像只用于预测展示，不参与 Dice/HD95。
- 训练阶段只保留含前景目标的二维切片，最终生成 704 张前景训练切片。
- 验证阶段保留完整三维体，以 `.npy.h5` 格式保存。
- 类别设置按二分类处理，标签应整理为背景与前景两类。
- 固定随机种子为 2026。

论文中的原始目录名：

```text
data/MyDataset/averaged-training-images
data/MyDataset/averaged-training-labels
data/MyDataset/averaged-testing-images
```

公开来源确认：

这些目录名已经回溯到 Synapse 上的 [Multi-Atlas Labeling Beyond the Cranial Vault](https://www.synapse.org/Synapse:syn3193805) 项目：

| 论文目录 | Synapse 实体 | 已确认子文件数 |
| --- | --- | ---: |
| `averaged-training-images` | [`syn10285054`](https://www.synapse.org/Synapse:syn10285054) | 83 |
| `averaged-training-labels` | [`syn10285076`](https://www.synapse.org/Synapse:syn10285076) | 83 |
| `averaged-testing-images` | [`syn10284975`](https://www.synapse.org/Synapse:syn10284975) | 72 |

`data_sources/synapse_mydataset_manifest.json` 是通过 Synapse REST API 重新抓取的实体清单，已经确认 83 个训练图像与 83 个训练标签可以按 `DETxxxx_avg` / `DETxxxx_avg_seg` 成对匹配。真实文件下载可能需要 Synapse 账号、项目访问权限和数据条款确认。

## 2. MSD Heart 补充数据集

论文保留的信息：

- 数据集为 Medical Segmentation Decathlon 的 Task02 Heart。
- 任务为 MRI 左心房分割，实验中整理成背景/左心房二分类。
- 有效训练病例 20 例，公开测试病例 10 例。
- 实验划分为 16 例训练、4 例验证，公开测试病例只用于归档和预测流程验证。
- 预处理采用百分位数裁剪与归一化。
- 最终生成 1087 张前景训练切片。
- 验证病例在论文中保留为 `la_016`、`la_024`、`la_010`、`la_026`。

公开来源：

MSD Heart 可通过 Medical Segmentation Decathlon 的公开数据发布渠道重新获取。当前已验证可访问的归档地址为 `https://msd-for-monai.s3-us-west-2.amazonaws.com/Task02_Heart.tar`，远端 `Content-Length` 为 `455721472` 字节。复建时优先保留原始压缩包、解压目录、转换脚本和划分列表，避免后续再次只剩结果没有数据链路。

## 3. 目标 TransUNet 数据格式

训练切片：

```text
data/MyDataset/case001_slice001.npz
```

每个 `.npz` 文件至少包含：

```text
image: float32, shape = [H, W]
label: uint8/int, shape = [H, W]
```

验证体：

```text
data/MyDataset/case067.npy.h5
```

每个 `.npy.h5` 文件至少包含：

```text
image: float32, shape = [D, H, W]
label: uint8/int, shape = [D, H, W]
```

列表文件：

```text
data/MyDataset/lists/train.txt
data/MyDataset/lists/test_vol.txt
```

`train.txt` 每行写训练切片名，不带 `.npz`；`test_vol.txt` 每行写验证体名，不带 `.npy.h5`。

## 4. 现在可以先做的事

先用 demo 数据验证入口：

```powershell
python scripts/create_demo_dataset.py --root data/MyDataset --train-cases 2 --val-cases 1 --slices-per-case 3 --image-size 224
python scripts/inspect_dataset.py --root data/MyDataset --list-dir data/MyDataset/lists
python train.py --dry_run --dataset MyDataset
python test.py --dry_run --dataset MyDataset
```

抓取论文主数据集 Synapse 清单：

```powershell
python scripts/fetch_synapse_manifest.py --output data_sources/synapse_mydataset_manifest.json --commands-output data_sources/download_mydataset_synapse.ps1
```

检查 MSD Heart 远端归档：

```powershell
python scripts/download_msd_heart.py --check-only
```

检查已下载的 MSD Heart 归档结构：

```powershell
python scripts/inspect_msd_heart_archive.py --archive data/MSD_Heart/raw/Task02_Heart.tar --output data_sources/msd_heart_manifest.json --hash
```

拿回真实数据后，使用 `scripts/prepare_dataset_from_nifti.py` 完成以下流程：

```text
原始 NIfTI -> 图像/标签配对检查 -> 二分类标签转换 -> 归一化 -> 固定划分 -> 前景切片生成 -> h5 验证体生成 -> 列表文件写入 -> inspect_dataset 自检
```

当前脚本已经支持 dry-run 配对/划分检查和真实转换入口。真实转换需要安装 `SimpleITK`、`h5py` 和 `scipy`，并且必须用 `scripts/inspect_dataset.py` 复查生成结果。

主用公开数据集示例：

```powershell
python scripts/prepare_dataset_from_nifti.py `
  --image-dir data/MyDataset/raw/averaged-training-images `
  --label-dir data/MyDataset/raw/averaged-training-labels `
  --out-root data/MyDataset `
  --train-cases 66 `
  --seed 2026 `
  --normalization max
```

MSD Heart 示例：

```powershell
python scripts/prepare_dataset_from_nifti.py `
  --image-dir data/MSD_Heart/raw/imagesTr `
  --label-dir data/MSD_Heart/raw/labelsTr `
  --out-root data/MSD_Heart `
  --train-cases 16 `
  --validation-case-ids la_016 la_024 la_010 la_026 `
  --seed 2026 `
  --normalization percentile
```

## 5. 当前本机验证状态

本机已完成 MSD Heart 的真实转换与自检：

```text
prepared root: work/datasets/MSD_Heart/prepared
train entries: 1087
validation volumes: 4
missing train npz: 0
missing validation h5: 0
```

本机已下载 TransUNet 官方 R50+ViT-B_16 ImageNet21k 权重：

```text
path: work/models/vit_checkpoint/imagenet21k/R50+ViT-B_16.npz
url: https://storage.googleapis.com/vit_models/imagenet21k/R50%2BViT-B_16.npz
size: 461217452 bytes
sha256: ff009bf39bb4f9198b834cfe46aba2bfdaf730e933ab3e3c4b1edf4226eaafbe
```

模型加载与前向 smoke test 已通过，输出 logits shape 为 `[1, 2, 224, 224]`。这证明当前环境、官方权重、网络结构和真实 prepared 数据可以打通到模型输出；完整论文指标仍需要正式训练或可用的已训练 `.pth` checkpoint。
