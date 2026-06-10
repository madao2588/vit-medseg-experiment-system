from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate the local V-Net baseline on prepared Synapse volumes.")
    parser.add_argument("--volume-path", required=True, help="Prepared dataset root containing validation .h5 files.")
    parser.add_argument("--list-dir", required=True, help="Directory containing test_vol.txt.")
    parser.add_argument("--snapshot-path", help="Directory containing epoch checkpoints.")
    parser.add_argument("--checkpoint-path", help="Explicit checkpoint path. Overrides --snapshot-path.")
    parser.add_argument("--metrics-output", help="Write validation metrics to JSON or CSV.")
    parser.add_argument("--num-classes", type=int, default=9, help="Number of segmentation classes.")
    parser.add_argument("--img-size", type=int, default=224, help="Network input size.")
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"], help="Evaluation device.")
    parser.add_argument("--case-limit", type=int, default=0, help="Evaluate only the first N validation cases.")
    parser.add_argument("--dry-run", action="store_true", help="Validate paths without importing torch.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    volume_path = Path(args.volume_path)
    list_dir = Path(args.list_dir)
    case_names = _load_case_names(list_dir)
    checkpoint_path = _resolve_checkpoint(args.snapshot_path, args.checkpoint_path)
    selected_cases = case_names[: args.case_limit] if args.case_limit > 0 else case_names

    for case_name in selected_cases:
        _resolve_case_path(volume_path, case_name)

    print("model: vnet_baseline")
    print("volume_path:", volume_path)
    print("list_dir:", list_dir)
    print("case_count:", len(selected_cases))
    print("num_classes:", args.num_classes)
    print("img_size:", args.img_size)
    print("device:", args.device)
    print("checkpoint_path:", checkpoint_path)
    print("metrics_output:", args.metrics_output)

    if args.dry_run:
        print("Dry run complete. V-Net evaluation command is valid; real inference was not started.")
        return 0

    summary = _run_evaluation(args, volume_path, selected_cases, checkpoint_path)
    if args.metrics_output:
        _write_metrics_output(args.metrics_output, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _load_case_names(list_dir: Path) -> list[str]:
    test_list = list_dir / "test_vol.txt"
    if not test_list.exists():
        raise FileNotFoundError(f"validation list not found: {test_list}")
    case_names = [line.strip() for line in test_list.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not case_names:
        raise ValueError(f"No validation cases found in {test_list}")
    return case_names


def _resolve_checkpoint(snapshot_path: str | None, checkpoint_path: str | None) -> Path:
    if checkpoint_path:
        checkpoint = Path(checkpoint_path)
        if not checkpoint.exists():
            raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
        return checkpoint
    if not snapshot_path:
        raise ValueError("Either --checkpoint-path or --snapshot-path is required.")
    snapshot_dir = Path(snapshot_path)
    if not snapshot_dir.exists():
        raise FileNotFoundError(f"snapshot directory not found: {snapshot_dir}")
    best = snapshot_dir / "best_model.pth"
    if best.exists():
        return best
    candidates = sorted(
        snapshot_dir.glob("epoch_*.pth"),
        key=lambda path: _epoch_number(path.name),
    )
    if not candidates:
        raise FileNotFoundError(f"No epoch_*.pth checkpoints found in {snapshot_dir}")
    return candidates[-1]


def _epoch_number(name: str) -> int:
    match = re.search(r"epoch_(\d+)\.pth$", name)
    return int(match.group(1)) if match else -1


def _resolve_case_path(volume_path: Path, case_name: str) -> Path:
    candidates = [
        volume_path / case_name,
        volume_path / f"{case_name}.npy.h5",
        volume_path / f"{case_name}.h5",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"validation volume not found for {case_name}: checked {candidates}")


def _run_evaluation(args: argparse.Namespace, volume_path: Path, case_names: list[str], checkpoint_path: Path) -> dict[str, object]:
    import h5py
    import numpy as np
    import torch
    from medpy import metric
    from networks.vnet_slice import VNetSliceBaseline
    from scipy.ndimage import zoom

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false.")
    device = torch.device(args.device)
    model = VNetSliceBaseline(args.num_classes).to(device)
    state_dict = torch.load(checkpoint_path, map_location=device)
    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]
    model.load_state_dict(state_dict)
    model.eval()

    def calculate_metric_percase(pred, gt):
        pred = pred.copy()
        gt = gt.copy()
        pred[pred > 0] = 1
        gt[gt > 0] = 1
        if pred.sum() > 0 and gt.sum() > 0:
            return metric.binary.dc(pred, gt), metric.binary.hd95(pred, gt)
        if pred.sum() > 0 and gt.sum() == 0:
            return 1, 0
        return 0, 0

    def predict_volume(image):
        if image.ndim == 2:
            image = image[None, :, :]
        prediction = np.zeros(image.shape, dtype=np.int16)
        for index in range(image.shape[0]):
            image_slice = image[index].astype(np.float32)
            height, width = image_slice.shape
            if (height, width) != (args.img_size, args.img_size):
                image_slice = zoom(image_slice, (args.img_size / height, args.img_size / width), order=3)
            std = float(image_slice.std())
            image_slice = (image_slice - float(image_slice.mean())) / max(std, 1e-6)
            input_tensor = torch.from_numpy(image_slice).unsqueeze(0).unsqueeze(0).float().to(device)
            with torch.no_grad():
                logits = model(input_tensor)
                output = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy()
            if (height, width) != (args.img_size, args.img_size):
                output = zoom(output, (height / args.img_size, width / args.img_size), order=0)
            prediction[index] = output.astype(np.int16)
        return prediction

    metric_list = np.zeros((args.num_classes - 1, 2), dtype=np.float64)
    case_metrics: list[dict[str, object]] = []
    for case_index, case_name in enumerate(case_names, start=1):
        case_path = _resolve_case_path(volume_path, case_name)
        with h5py.File(case_path, "r") as handle:
            image = handle["image"][:]
            label = handle["label"][:]
        prediction = predict_volume(image)
        metric_i = []
        for class_index in range(1, args.num_classes):
            metric_i.append(calculate_metric_percase(prediction == class_index, label == class_index))
        metric_array = np.array(metric_i)
        metric_list += metric_array
        case_mean_dice = float(np.mean(metric_array, axis=0)[0])
        case_mean_hd95 = float(np.mean(metric_array, axis=0)[1])
        case_metrics.append(
            {
                "case": case_name,
                "mean_dice": case_mean_dice,
                "mean_iou": float(_iou_from_dice(case_mean_dice)),
                "mean_hd95": case_mean_hd95,
                "classes": [
                    {
                        "class": class_index,
                        "dice": float(dice),
                        "iou": float(_iou_from_dice(float(dice))),
                        "hd95": float(hd95),
                    }
                    for class_index, (dice, hd95) in enumerate(metric_i, start=1)
                ],
            }
        )
        print(
            f"case {case_index}/{len(case_names)} {case_name}: "
            f"mean_dice={case_mean_dice:.6f} mean_hd95={case_mean_hd95:.6f}",
            flush=True,
        )

    metric_list = metric_list / len(case_names)
    class_summary = []
    for class_index in range(1, args.num_classes):
        class_dice = float(metric_list[class_index - 1][0])
        class_summary.append(
            {
                "class": class_index,
                "dice": class_dice,
                "iou": float(_iou_from_dice(class_dice)),
                "hd95": float(metric_list[class_index - 1][1]),
            }
        )
    mean_dice = float(np.mean(metric_list, axis=0)[0])
    mean_hd95 = float(np.mean(metric_list, axis=0)[1])
    return {
        "model": "vnet_baseline",
        "model_label": "V-Net baseline",
        "dataset": "OfficialSynapse",
        "num_classes": args.num_classes,
        "checkpoint": str(checkpoint_path),
        "case_count": len(case_names),
        "mean_dice": mean_dice,
        "mean_iou": float(_iou_from_dice(mean_dice)),
        "mean_hd95": mean_hd95,
        "classes": class_summary,
        "cases": case_metrics,
    }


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


if __name__ == "__main__":
    raise SystemExit(main())
