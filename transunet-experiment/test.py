from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from pathlib import Path

from datasets.dataset_mydataset import load_dataset_config
from train import build_snapshot_path

TRANSUNET_MODEL_VARIANTS = {
    "transunet_r50": "TransUNet_R50",
    "transunet_se": "SE-TransUNet_R50",
    "transunet_eca": "ECA-TransUNet_R50",
    "transunet_attention_skip": "Attention Skip TransUNet_R50",
    "transunet_attention_skip_focal": "Attention Skip + Focal Loss TransUNet_R50",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Recovered TransUNet R50-ViT-B_16 inference entry.")
    parser.add_argument("--volume_path", type=str, help="root dir for validation volume data")
    parser.add_argument("--dataset", type=str, default="MyDataset", help="experiment name")
    parser.add_argument("--num_classes", type=int, help="output channel of network")
    parser.add_argument("--list_dir", type=str, help="list dir")
    parser.add_argument("--max_iterations", type=int, default=10000, help="maximum iteration")
    parser.add_argument("--max_epochs", type=int, default=150, help="maximum epoch")
    parser.add_argument("--batch_size", type=int, default=2, help="batch size")
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"], help="inference device")
    parser.add_argument("--img_size", type=int, default=224, help="input patch size of network input")
    parser.add_argument("--is_savenii", action="store_true", help="whether to save results during inference")
    parser.add_argument("--n_skip", type=int, default=3, help="number of skip-connects")
    parser.add_argument("--vit_name", type=str, default="R50-ViT-B_16", help="ViT model")
    parser.add_argument("--test_save_dir", type=str, default="../predictions", help="prediction output directory")
    parser.add_argument("--deterministic", type=int, default=1, help="whether use deterministic inference")
    parser.add_argument("--base_lr", type=float, default=0.01, help="training learning rate used in snapshot name")
    parser.add_argument("--seed", type=int, default=1234, help="random seed")
    parser.add_argument("--vit_patches_size", type=int, default=16, help="vit patches size")
    parser.add_argument("--config", type=str, default="configs/mydataset.json", help="dataset config JSON")
    parser.add_argument("--z_spacing", type=float, help="volume z spacing for HD95")
    parser.add_argument("--snapshot_path", type=str, help="override trained checkpoint directory")
    parser.add_argument("--metrics_output", type=str, help="write validation metrics to JSON or CSV")
    parser.add_argument(
        "--model_variant",
        choices=tuple(TRANSUNET_MODEL_VARIANTS),
        default="transunet_r50",
        help="paper ablation variant to match the trained checkpoint",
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
    args.volume_path = str(selected.get("test_volume_path", selected["root_path"])) if args.volume_path is None else args.volume_path
    args.list_dir = str(selected["list_dir"]) if args.list_dir is None else args.list_dir
    args.z_spacing = float(selected.get("z_spacing", 1.0)) if args.z_spacing is None else args.z_spacing
    args.is_pretrain = True

    snapshot_path = args.snapshot_path if args.snapshot_path else build_snapshot_path(args)
    if not hasattr(args, "exp"):
        args.exp = "TU_" + args.dataset + str(args.img_size)
    print("dataset_config keys:", dataset_config.keys())
    print("args.dataset:", args.dataset)
    print("args.num_classes:", args.num_classes)
    print("volume_path:", args.volume_path)
    print("list_dir:", args.list_dir)
    print("z_spacing:", args.z_spacing)
    print("device:", args.device)
    print("model_variant:", args.model_variant)
    print("model_label:", TRANSUNET_MODEL_VARIANTS[args.model_variant])
    print("snapshot_path:", snapshot_path)
    print("metrics_output:", args.metrics_output)

    if args.dry_run:
        print("Dry run complete. Install/bootstrap TransUNet dependencies before real inference.")
        return 0

    _run_inference(args, snapshot_path)
    return 0


def _iou_from_dice(dice: float) -> float:
    denominator = 2.0 - dice
    return dice / denominator if denominator > 0 else 0.0


def _write_metrics_output(path: str, summary: dict[str, object]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix.lower() == ".csv":
        with output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["model", "dice", "iou", "hd95", "checkpoint", "cases"])
            writer.writeheader()
            writer.writerow(
                {
                    "model": summary["model"],
                    "dice": f"{summary['mean_dice']:.6f}",
                    "iou": f"{summary['mean_iou']:.6f}",
                    "hd95": f"{summary['mean_hd95']:.6f}",
                    "checkpoint": summary["checkpoint"],
                    "cases": summary["case_count"],
                }
            )
        return
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def inference(args: argparse.Namespace, model, checkpoint_path: str, test_save_path: str | None = None) -> dict[str, object]:
    import logging

    import numpy as np
    from torch.utils.data import DataLoader
    from tqdm import tqdm
    from utils import test_single_volume

    db_test = args.Dataset(base_dir=args.volume_path, split="test_vol", list_dir=args.list_dir)
    testloader = DataLoader(db_test, batch_size=1, shuffle=False, num_workers=1)
    logging.info("%s test iterations per epoch", len(testloader))
    model.eval()
    metric_list = 0.0
    case_metrics: list[dict[str, object]] = []
    for i_batch, sampled_batch in tqdm(enumerate(testloader)):
        image, label, case_name = sampled_batch["image"], sampled_batch["label"], sampled_batch["case_name"][0]
        metric_i = test_single_volume(
            image,
            label,
            model,
            classes=args.num_classes,
            patch_size=[args.img_size, args.img_size],
            test_save_path=test_save_path,
            case=case_name,
            z_spacing=args.z_spacing,
        )
        metric_list += np.array(metric_i)
        class_metrics = [
            {
                "class": class_index,
                "dice": float(dice),
                "iou": float(_iou_from_dice(float(dice))),
                "hd95": float(hd95),
            }
            for class_index, (dice, hd95) in enumerate(metric_i, start=1)
        ]
        case_mean_dice = float(np.mean(metric_i, axis=0)[0])
        case_mean_hd95 = float(np.mean(metric_i, axis=0)[1])
        case_metrics.append(
            {
                "case": case_name,
                "mean_dice": case_mean_dice,
                "mean_iou": float(_iou_from_dice(case_mean_dice)),
                "mean_hd95": case_mean_hd95,
                "classes": class_metrics,
            }
        )
        logging.info(
            "idx %d case %s mean_dice %f mean_hd95 %f",
            i_batch,
            case_name,
            np.mean(metric_i, axis=0)[0],
            np.mean(metric_i, axis=0)[1],
        )
    metric_list = metric_list / len(db_test)
    class_summary = []
    for i in range(1, args.num_classes):
        logging.info("Mean class %d mean_dice %f mean_hd95 %f", i, metric_list[i - 1][0], metric_list[i - 1][1])
        class_dice = float(metric_list[i - 1][0])
        class_summary.append(
            {
                "class": i,
                "dice": class_dice,
                "iou": float(_iou_from_dice(class_dice)),
                "hd95": float(metric_list[i - 1][1]),
            }
        )
    performance = np.mean(metric_list, axis=0)[0]
    mean_hd95 = np.mean(metric_list, axis=0)[1]
    mean_dice = float(performance)
    mean_iou = float(_iou_from_dice(mean_dice))
    mean_hd95 = float(mean_hd95)
    logging.info("Testing performance in best val model: mean_dice : %f mean_hd95 : %f", performance, mean_hd95)
    model_name = "transunet_r50_vit_b16" if args.model_variant == "transunet_r50" else args.model_variant
    summary = {
        "model": model_name,
        "model_label": TRANSUNET_MODEL_VARIANTS[args.model_variant],
        "dataset": args.dataset,
        "num_classes": args.num_classes,
        "checkpoint": checkpoint_path,
        "case_count": len(db_test),
        "mean_dice": mean_dice,
        "mean_iou": mean_iou,
        "mean_hd95": mean_hd95,
        "classes": class_summary,
        "cases": case_metrics,
    }
    if args.metrics_output:
        _write_metrics_output(args.metrics_output, summary)
        logging.info("Wrote validation metrics to %s", args.metrics_output)
    return summary


def _run_inference(args: argparse.Namespace, snapshot_path: str) -> None:
    import logging

    import numpy as np
    import torch
    import torch.backends.cudnn as cudnn
    from datasets.dataset_synapse import Synapse_dataset
    from networks.vit_seg_modeling import CONFIGS as CONFIGS_ViT_seg
    from networks.vit_seg_modeling import VisionTransformer as ViT_seg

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

    args.Dataset = Synapse_dataset
    config_vit = CONFIGS_ViT_seg[args.vit_name]
    config_vit.n_classes = args.num_classes
    config_vit.n_skip = args.n_skip
    config_vit.model_variant = args.model_variant
    config_vit.patches.size = (args.vit_patches_size, args.vit_patches_size)
    if args.vit_name.find("R50") != -1:
        config_vit.patches.grid = (int(args.img_size / args.vit_patches_size), int(args.img_size / args.vit_patches_size))
    device = torch.device(args.device)
    net = ViT_seg(
        config_vit,
        img_size=args.img_size,
        num_classes=config_vit.n_classes,
        model_variant=args.model_variant,
    ).to(device)

    snapshot = Path(snapshot_path) / "best_model.pth"
    if not snapshot.exists():
        snapshot = Path(str(snapshot).replace("best_model", "epoch_" + str(args.max_epochs - 1)))
    if not snapshot.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {snapshot}")
    net.load_state_dict(torch.load(snapshot, map_location=device))
    snapshot_name = Path(snapshot_path).name

    log_folder = Path("./test_log") / ("test_log_" + args.exp)
    log_folder.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=str(log_folder / f"{snapshot_name}.txt"),
        level=logging.INFO,
        format="[%(asctime)s.%(msecs)03d] %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    logging.info(snapshot_name)

    if args.is_savenii:
        test_save_path = os.path.join(args.test_save_dir, args.exp, snapshot_name)
        os.makedirs(test_save_path, exist_ok=True)
    else:
        test_save_path = None
    summary = inference(args, net, str(snapshot), test_save_path)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
