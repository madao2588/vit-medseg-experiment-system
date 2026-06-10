from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Load TransUNet R50+ViT-B_16 weights and run one forward pass on a dataset slice."
    )
    parser.add_argument("--dataset-root", required=True, help="Prepared dataset root containing npz slices and lists.")
    parser.add_argument("--list-dir", help="List directory. Defaults to <dataset-root>/lists.")
    parser.add_argument("--model-path", required=True, help="Path to R50+ViT-B_16.npz pretrained checkpoint.")
    parser.add_argument("--sample", help="Optional sample name or npz path. Defaults to the first train.txt entry.")
    parser.add_argument("--vit-name", default="R50-ViT-B_16", help="Vision Transformer config name.")
    parser.add_argument("--num-classes", type=int, default=2, help="Segmentation class count.")
    parser.add_argument("--n-skip", type=int, default=3, help="Number of decoder skip connections.")
    parser.add_argument("--img-size", type=int, default=224, help="Model input size.")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="Torch device for the smoke test.")
    parser.add_argument("--json", action="store_true", help="Print a JSON report.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    report = run_smoke_test(args)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(f"status: {report['status']}")
        print(f"sample: {report['sample']}")
        print(f"input_shape: {report['input_shape']}")
        print(f"logits_shape: {report['logits_shape']}")
        print(f"model_path: {report['model_path']}")
    return 0


def run_smoke_test(args: argparse.Namespace) -> dict[str, Any]:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from networks.vit_seg_modeling import CONFIGS as CONFIGS_ViT_seg
    from networks.vit_seg_modeling import VisionTransformer as ViT_seg

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false.")

    dataset_root = Path(args.dataset_root)
    model_path = Path(args.model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Pretrained weights not found: {model_path}")

    sample_path = resolve_sample_path(dataset_root, Path(args.list_dir) if args.list_dir else None, args.sample)
    sample = np.load(sample_path)
    image = np.asarray(sample["image"], dtype=np.float32)
    image_tensor = torch.from_numpy(image).unsqueeze(0).unsqueeze(0)
    if tuple(image_tensor.shape[-2:]) != (args.img_size, args.img_size):
        image_tensor = F.interpolate(image_tensor, size=(args.img_size, args.img_size), mode="bilinear", align_corners=False)

    device = torch.device(args.device)
    image_tensor = image_tensor.to(device)

    config_vit = CONFIGS_ViT_seg[args.vit_name]
    config_vit.n_classes = args.num_classes
    config_vit.n_skip = args.n_skip
    if args.vit_name.find("R50") != -1:
        config_vit.patches.grid = (int(args.img_size / 16), int(args.img_size / 16))

    model = ViT_seg(config_vit, img_size=args.img_size, num_classes=config_vit.n_classes).to(device)
    model.eval()
    weights = np.load(model_path)
    model.load_from(weights=weights)

    with torch.no_grad():
        logits = model(image_tensor)

    return {
        "status": "ok",
        "sample": str(sample_path),
        "input_shape": list(image_tensor.shape),
        "logits_shape": list(logits.shape),
        "logits_min": float(logits.min().cpu()),
        "logits_max": float(logits.max().cpu()),
        "model_path": str(model_path),
        "vit_name": args.vit_name,
        "device": str(device),
    }


def resolve_sample_path(dataset_root: Path, list_dir: Path | None, sample: str | None) -> Path:
    if sample:
        sample_path = Path(sample)
        if sample_path.suffix != ".npz":
            sample_path = dataset_root / f"{sample}.npz"
        elif not sample_path.is_absolute():
            sample_path = dataset_root / sample_path
        if sample_path.exists():
            return sample_path
        raise FileNotFoundError(f"Sample not found: {sample_path}")

    train_list = (list_dir or dataset_root / "lists") / "train.txt"
    if train_list.exists():
        for line in train_list.read_text(encoding="utf-8").splitlines():
            entry = line.strip()
            if entry:
                sample_path = dataset_root / f"{entry}.npz"
                if sample_path.exists():
                    return sample_path

    matches = sorted(dataset_root.glob("*.npz"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"No npz samples found under {dataset_root}")


if __name__ == "__main__":
    raise SystemExit(main())
