# TransUNet 医学图像分割实验复原包

这个目录用于恢复毕业设计中的 ViT/TransUNet 医学图像分割实验流程。它和软著主体软件分开：本目录用于实验复现、GitHub 说明和后续补实验，软著源代码主体仍建议使用 `vit-medseg-soft-copyright-rebuild`。

当前版本已经补齐训练入口、测试入口、trainer、网络结构、损失函数、Synapse/MyDataset 风格数据读取、数据复建脚本、环境检查、官方预训练权重下载脚本和模型前向 smoke test。没有启动完整训练。

## 已恢复内容

```text
train.py                         恢复后的训练入口，支持 dry-run
test.py                          恢复后的推理/测试入口，支持 dry-run
trainer.py                       TransUNet 训练循环
utils.py                         DiceLoss 和单病例推理评估工具
networks/                        TransUNet 网络结构
configs/mydataset.json            MyDataset 与 MSD_Heart 配置和论文证据字段
datasets/dataset_mydataset.py     数据集配置加载器
datasets/dataset_synapse.py       Synapse 风格 npz/h5 数据读取器
scripts/create_demo_dataset.py    无真实 data 时生成最小 demo 数据
scripts/inspect_dataset.py        检查 train.txt、test_vol.txt、npz/h5 是否匹配
scripts/prepare_dataset_from_nifti.py
                                  从公开 NIfTI 数据生成 TransUNet npz/h5，支持 dry-run
scripts/fetch_synapse_manifest.py 抓取论文 MyDataset 对应的 Synapse 实体清单
scripts/download_msd_heart.py     检查或下载 MSD Task02 Heart 归档
scripts/inspect_msd_heart_archive.py
                                  不解压检查 MSD Heart tar 结构和病例清单
scripts/download_pretrained_vit.py
                                  下载/校验官方 R50+ViT-B_16 ImageNet21k 权重
scripts/smoke_model_forward.py    加载官方权重并对真实切片做一次前向
scripts/smoke_train_step.py       加载官方权重并完成一次真实单步训练 smoke test
scripts/check_cuda.py             检测 NVIDIA 驱动、nvidia-smi 与 PyTorch CUDA 状态
scripts/bootstrap_cuda.ps1        CUDA 版 PyTorch 安装 dry-run/显式安装脚本
scripts/check_environment.py      环境依赖检查
scripts/run_dry_run.ps1           本地 dry-run 验证脚本
requirements-py312-cpu.txt        当前 Windows/Python 3.12 CPU 环境依赖
requirements-py312-cuda-torch-cu126.txt
                                  可选 CUDA 12.6 PyTorch wheel 配置
configs/runtime_profiles.json     CPU/CUDA smoke profile 配置
archive/original_train_2026-04.py 本地残留 train.py 原始归档
licenses/TransUNet-LICENSE        第三方 Apache-2.0 许可证
DATA_RECONSTRUCTION.md            根据论文/PPT整理的数据复建说明
data_sources/                     论文数据源清单、下载命令和来源说明
THIRD_PARTY.md                    第三方来源和许可证说明
```

## 论文中的数据复建结论

主用公开数据集的论文目录名为：

```text
data/MyDataset/averaged-training-images
data/MyDataset/averaged-training-labels
data/MyDataset/averaged-testing-images
```

这些目录名已经回溯到 Synapse 上的 Multi-Atlas Labeling Beyond the Cranial Vault 公开数据集结构：`averaged-training-images` = `syn10285054`，`averaged-training-labels` = `syn10285076`，`averaged-testing-images` = `syn10284975`。论文中确认的规模是：83 例有标签图像、83 例标签、72 例无标签测试图像；实验划分为 66 例训练、17 例验证，并生成 704 张前景训练切片。

MSD Heart 是补充公开数据集，论文中按 MSD Task02 Heart 左心房 MRI 二分类分割处理：20 例有效训练病例划分为 16 例训练和 4 例验证，另有 10 例无标签测试病例；最终生成 1087 张前景训练切片。

## 数据目录格式

真实训练前，需要把原始 NIfTI 数据转换成 TransUNet/Synapse 风格的二维训练切片与三维验证体：

```text
data/MyDataset/
  case001_slice001.npz       # npz 内含 image、label，二维训练切片
  case001_slice002.npz
  case067.npy.h5             # h5 内含 image、label，三维验证体
  lists/
    train.txt                # 每行是 case001_slice001，不带 .npz
    test_vol.txt             # 每行是 case067，不带 .npy.h5
```

缺真实数据时，可先生成最小 demo 数据验证代码入口：

```powershell
python scripts/create_demo_dataset.py --root data/MyDataset --train-cases 2 --val-cases 1 --slices-per-case 3 --image-size 224
python scripts/inspect_dataset.py --root data/MyDataset --list-dir data/MyDataset/lists
python train.py --dry_run --dataset MyDataset
python test.py --dry_run --dataset MyDataset
```

抓取 Synapse 文件清单并生成下载命令：

```powershell
python scripts/fetch_synapse_manifest.py --output data_sources/synapse_mydataset_manifest.json --commands-output data_sources/download_mydataset_synapse.ps1
```

检查 MSD Heart 归档：

```powershell
python scripts/download_msd_heart.py --check-only
```

如果当前环境没有安装 `h5py`，demo 脚本会生成 `.volume.npz` 作为验证体占位；真实推理仍需要安装 `h5py` 并生成 `.npy.h5` 文件。

真实 NIfTI 数据拿回后，先 dry-run 检查配对和划分：

```powershell
python scripts/prepare_dataset_from_nifti.py `
  --image-dir data/MyDataset/raw/averaged-training-images `
  --label-dir data/MyDataset/raw/averaged-training-labels `
  --out-root data/MyDataset `
  --train-cases 66 `
  --seed 2026 `
  --dry-run
```

依赖装齐后去掉 `--dry-run` 执行转换。主用公开数据集建议使用 `--normalization max`；MSD Heart 建议使用 `--normalization percentile --train-cases 16`。

## 本机已配置环境与模型

当前工作区已创建 Python 虚拟环境：

```text
work/venvs/transunet
```

因当前是 Windows + Python 3.12，原始 `requirements.txt` 中的 `torch==1.4.0`、`torchvision==0.5.0` 不可直接安装；本机使用 `requirements-py312-cuda-torch-cu126.txt` 对应的 CUDA wheel 环境，已验证：

```text
Python 3.12.13
torch 2.12.0+cu126
torchvision 0.27.0+cu126
torchaudio 2.11.0+cu126
numpy 2.4.4
h5py 3.16.0
scipy 1.17.1
```

官方 R50+ViT-B_16 ImageNet21k 预训练权重已下载到：

```text
work/models/vit_checkpoint/imagenet21k/R50+ViT-B_16.npz
```

权重信息：

```text
URL: https://storage.googleapis.com/vit_models/imagenet21k/R50%2BViT-B_16.npz
Size: 461217452 bytes
SHA256: ff009bf39bb4f9198b834cfe46aba2bfdaf730e933ab3e3c4b1edf4226eaafbe
```

已用真实转换后的 MSD Heart 切片跑通模型加载和 CPU 前向：

```powershell
python outputs/vit-transunet-experiment-rebuild/scripts/smoke_model_forward.py `
  --dataset-root work/datasets/MSD_Heart/prepared `
  --list-dir work/datasets/MSD_Heart/prepared/lists `
  --model-path work/models/vit_checkpoint/imagenet21k/R50+ViT-B_16.npz `
  --device cpu `
  --json
```

## CUDA 配置

当前包已经预留 CUDA profile 和网页一键执行 job，并已安装 CUDA 12.6 PyTorch wheel。先检查当前环境：

```powershell
work\venvs\transunet\Scripts\python.exe outputs\vit-transunet-experiment-rebuild\scripts\check_cuda.py --json
```

当前机器检测结果：

```text
GPU: NVIDIA GeForce RTX 4060
Driver: 591.86
torch: 2.12.0+cu126
torch.version.cuda: 12.6
torch.cuda.is_available: true
```

说明：显卡、驱动和 CUDA 版 PyTorch 已就绪。重新安装或修复 CUDA wheel 时，在本目录执行：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\bootstrap_cuda.ps1
powershell -ExecutionPolicy Bypass -File scripts\bootstrap_cuda.ps1 -Install
```

第一条命令只打印安装命令并做状态检查；第二条会强制重装 CUDA wheel。默认 CUDA wheel profile 是 `cu126`，配置文件在 `configs/runtime_profiles.json`。

已验证网页点击训练链路：在软著系统 `http://127.0.0.1:8765/dashboard.html#data` 点击“CUDA 快速训练”后，服务端调用本目录 `train.py`，在官方 TransUNet Synapse/BTCV prepared 数据上执行 2 个 optimizer step，并保存 checkpoint：

```text
work/training_runs/official_synapse_cuda_quick/step_2.pth
```

## 已补齐与仍缺事项

- 已补齐 MSD Heart 公开归档下载、解压、真实 NIfTI 转换、数据结构检查；本机生成 1087 张前景训练切片和 4 个验证体。
- 已补齐 Python CUDA 环境、官方 R50+ViT-B_16 权重下载、CPU 模型前向 smoke test 和 CPU 真实单步训练 smoke test。
- 已补齐 CUDA 检测脚本、CUDA wheel 安装脚本、CPU/CUDA runtime profile 和网页一键执行 job；当前已安装 CUDA 版 PyTorch，并完成 CUDA 状态检测、极小 tensor 验证和网页点击触发 CUDA 快速训练。
- MyDataset 真实文件下载与本地归档仍需要 Synapse 账号/条款确认。
- MyDataset 真实文件拿到后，还需要跑通 `scripts/prepare_dataset_from_nifti.py` 并确认生成 704 张前景训练切片。
- 如需完整训练指标，还需要正式训练轮次和完整验证集推理；当前已完成 CPU smoke test、CUDA 单步/快速训练链路验证。
- 原论文中的 ECA、SE、Attention Skip、Focal Loss 改进分支代码；当前包先恢复原始 TransUNet_R50 主干流程。

## 运行入口

```powershell
python train.py --dry_run --dataset MyDataset
python test.py --dry_run --dataset MyDataset
python scripts/download_pretrained_vit.py --output ../../work/models/vit_checkpoint/imagenet21k/R50+ViT-B_16.npz
python train.py --dataset MyDataset --vit_name R50-ViT-B_16 --pretrained_path ../../work/models/vit_checkpoint/imagenet21k/R50+ViT-B_16.npz --img_size 224 --batch_size 4 --seed 2026
python train.py --dataset OfficialSynapse --root_path ../../work/datasets/TransUNetDrive/prepared --list_dir ../../work/datasets/TransUNetDrive/prepared/lists --pretrained_path ../../work/models/vit_checkpoint/imagenet21k/R50+ViT-B_16.npz --num_classes 9 --device cuda --max_epochs 1 --max_train_steps 2 --batch_size 1 --num_workers 0 --snapshot_path ../../work/training_runs/official_synapse_cuda_quick
python train.py --dataset OfficialSynapse --root_path ../../work/datasets/TransUNetDrive/prepared --list_dir ../../work/datasets/TransUNetDrive/prepared/lists --pretrained_path ../../work/models/vit_checkpoint/imagenet21k/R50+ViT-B_16.npz --num_classes 9 --device cuda --max_epochs 50 --checkpoint_interval 10 --batch_size 1 --num_workers 0 --snapshot_path ../../work/training_runs/official_synapse_cuda_full
```

官方 TransUNet 代码来自 `Beckschen/TransUNet`，Apache-2.0 License。它适合放在 GitHub 实验复现包中，但不建议直接作为软著独立源代码主体。
