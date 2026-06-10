from __future__ import annotations

import argparse
import os
import random
from pathlib import Path

from datasets.dataset_mydataset import load_dataset_config

TRANSUNET_MODEL_VARIANTS = {
    "transunet_r50": "TransUNet_R50",
    "transunet_se": "SE-TransUNet_R50",
    "transunet_eca": "ECA-TransUNet_R50",
    "transunet_attention_skip": "Attention Skip TransUNet_R50",
    "transunet_attention_skip_focal": "Attention Skip + Focal Loss TransUNet_R50",
}


def effective_loss_name(model_variant: str) -> str:
    return "focal_dice" if model_variant == "transunet_attention_skip_focal" else "ce_dice"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Recovered TransUNet R50-ViT-B_16 training entry.")
    parser.add_argument("--root_path", type=str, help="root dir for data")
    parser.add_argument("--dataset", type=str, default="MyDataset", help="experiment name")
    parser.add_argument("--list_dir", type=str, help="list dir")
    parser.add_argument("--num_classes", type=int, help="output channel of network")
    parser.add_argument("--max_iterations", type=int, default=10000, help="maximum iteration")
    parser.add_argument("--max_epochs", type=int, default=150, help="maximum epoch")
    parser.add_argument("--batch_size", type=int, default=2, help="batch size")
    parser.add_argument("--n_gpu", type=int, default=1, help="total GPU")
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"], help="training device")
    parser.add_argument("--deterministic", type=int, default=1, help="deterministic training")
    parser.add_argument("--base_lr", type=float, default=0.01, help="learning rate")
    parser.add_argument("--img_size", type=int, default=224, help="image size")
    parser.add_argument("--seed", type=int, default=1234, help="random seed")
    parser.add_argument("--n_skip", type=int, default=3, help="number of skip-connects")
    parser.add_argument("--vit_name", type=str, default="R50-ViT-B_16", help="ViT model")
    parser.add_argument("--vit_patches_size", type=int, default=16, help="vit patches size")
    parser.add_argument("--config", type=str, default="configs/mydataset.json", help="dataset config JSON")
    parser.add_argument("--pretrained_path", type=str, help="override ImageNet21k npz pretrained checkpoint path")
    parser.add_argument("--snapshot_path", type=str, help="override checkpoint/log output directory")
    parser.add_argument("--max_train_steps", type=int, default=0, help="stop real training after N optimizer steps; 0 means full epochs")
    parser.add_argument("--train_slice_limit", type=int, default=0, help="limit training to the first N slices; 0 uses all slices")
    parser.add_argument("--checkpoint_interval", type=int, default=0, help="save a checkpoint every N epochs; 0 keeps the original schedule")
    parser.add_argument("--progress_interval", type=int, default=1, help="write one progress.jsonl event every N optimizer steps")
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader worker count")
    parser.add_argument(
        "--model_variant",
        choices=tuple(TRANSUNET_MODEL_VARIANTS),
        default="transunet_r50",
        help="paper ablation variant: transunet_r50, transunet_se, transunet_eca, transunet_attention_skip, or transunet_attention_skip_focal",
    )
    parser.add_argument("--dry_run", action="store_true", help="validate arguments without importing torch")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    dataset_config = load_dataset_config(args.config)
    if args.dataset not in dataset_config:
        raise ValueError(f"{args.dataset} is not in dataset_config; keys: {list(dataset_config.keys())}")

    selected = dataset_config[args.dataset]
    args.num_classes = int(selected["num_classes"]) if args.num_classes is None else args.num_classes
    args.root_path = str(selected["root_path"]) if args.root_path is None else args.root_path
    args.list_dir = str(selected["list_dir"]) if args.list_dir is None else args.list_dir
    pretrained_path = args.pretrained_path if args.pretrained_path else str(selected.get("pretrained_path", ""))

    snapshot_path = args.snapshot_path if args.snapshot_path else build_snapshot_path(args)
    print("dataset_config keys:", dataset_config.keys())
    print("args.dataset:", args.dataset)
    print("args.num_classes:", args.num_classes)
    print("args.root_path:", args.root_path)
    print("args.list_dir:", args.list_dir)
    print("device:", args.device)
    print("max_train_steps:", args.max_train_steps)
    print("train_slice_limit:", args.train_slice_limit)
    print("checkpoint_interval:", args.checkpoint_interval)
    print("progress_interval:", args.progress_interval)
    print("num_workers:", args.num_workers)
    print("model_variant:", args.model_variant)
    print("model_label:", TRANSUNET_MODEL_VARIANTS[args.model_variant])
    print("effective_loss:", effective_loss_name(args.model_variant))
    print("pretrained_path:", pretrained_path)
    print("snapshot_path:", snapshot_path)

    if args.dry_run:
        print("Dry run complete. Install/bootstrap TransUNet dependencies before real training.")
        return 0

    _run_training(args, snapshot_path, pretrained_path)
    return 0


def build_snapshot_path(args: argparse.Namespace) -> str:
    args.is_pretrain = True
    args.exp = "TU_" + args.dataset + str(args.img_size)
    snapshot_path = "../model/{}/{}".format(args.exp, "TU")
    snapshot_path = snapshot_path + "_pretrain" if args.is_pretrain else snapshot_path
    snapshot_path += "_" + args.vit_name
    snapshot_path += "_skip" + str(args.n_skip)
    if args.vit_patches_size != 16:
        snapshot_path += "_vitpatch" + str(args.vit_patches_size)
    if getattr(args, "model_variant", "transunet_r50") != "transunet_r50":
        snapshot_path += "_" + args.model_variant
    if args.max_iterations != 30000:
        snapshot_path += "_" + str(args.max_iterations)[0:2] + "k"
    if args.max_epochs != 30:
        snapshot_path += "_epo" + str(args.max_epochs)
    snapshot_path += "_bs" + str(args.batch_size)
    if args.base_lr != 0.01:
        snapshot_path += "_lr" + str(args.base_lr)
    snapshot_path += "_" + str(args.img_size)
    if args.seed != 1234:
        snapshot_path += "_s" + str(args.seed)
    return snapshot_path


def _run_training(args: argparse.Namespace, snapshot_path: str, pretrained_path: str) -> None:
    import numpy as np
    import torch
    import torch.backends.cudnn as cudnn
    from networks.vit_seg_modeling import CONFIGS as CONFIGS_ViT_seg
    from networks.vit_seg_modeling import VisionTransformer as ViT_seg
    from trainer import trainer_synapse

    if not args.deterministic:
        cudnn.benchmark = True
        cudnn.deterministic = False
    else:
        cudnn.benchmark = False
        cudnn.deterministic = True

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false.")
    if args.device == "cuda":
        torch.cuda.manual_seed(args.seed)

    os.makedirs(snapshot_path, exist_ok=True)
    model_variant = getattr(args, "model_variant", "transunet_r50")
    config_vit = CONFIGS_ViT_seg[args.vit_name]
    config_vit.n_classes = args.num_classes
    config_vit.n_skip = args.n_skip
    config_vit.model_variant = model_variant
    if pretrained_path:
        config_vit.pretrained_path = pretrained_path
    if args.vit_name.find("R50") != -1:
        config_vit.patches.grid = (
            int(args.img_size / args.vit_patches_size),
            int(args.img_size / args.vit_patches_size),
        )

    device = torch.device(args.device)
    net = ViT_seg(
        config_vit,
        img_size=args.img_size,
        num_classes=config_vit.n_classes,
        model_variant=model_variant,
    ).to(device)
    weights_path = Path(config_vit.pretrained_path)
    if not weights_path.exists():
        raise FileNotFoundError(f"Pretrained weights not found: {weights_path}")

    weights = np.load(weights_path)
    net.load_from(weights=weights)
    print(f"Loaded ViT pre-trained weights from {weights_path} successfully.")
    trainer_synapse(args, net, snapshot_path)


if __name__ == "__main__":
    raise SystemExit(main())
