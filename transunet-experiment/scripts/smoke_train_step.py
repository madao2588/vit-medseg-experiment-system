from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.smoke_model_forward import resolve_sample_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run one real TransUNet optimization step on a prepared dataset slice."
    )
    parser.add_argument("--dataset-root", required=True, help="Prepared dataset root containing npz slices and lists.")
    parser.add_argument("--list-dir", help="List directory. Defaults to <dataset-root>/lists.")
    parser.add_argument("--model-path", required=True, help="Path to R50+ViT-B_16.npz pretrained checkpoint.")
    parser.add_argument("--sample", help="Optional sample name or npz path. Defaults to the first foreground train slice.")
    parser.add_argument("--vit-name", default="R50-ViT-B_16", help="Vision Transformer config name.")
    parser.add_argument("--num-classes", type=int, default=9, help="Segmentation class count.")
    parser.add_argument("--n-skip", type=int, default=3, help="Number of decoder skip connections.")
    parser.add_argument("--img-size", type=int, default=224, help="Model input size.")
    parser.add_argument("--learning-rate", type=float, default=0.001, help="SGD learning rate for the smoke step.")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="Torch device for the smoke step.")
    parser.add_argument("--json", action="store_true", help="Print a JSON report.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    report = run_train_step(args)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(f"status: {report['status']}")
        print(f"sample: {report['sample']}")
        print(f"loss: {report['loss']}")
        print(f"parameter_delta_mean_abs: {report['parameter_delta_mean_abs']}")
    return 0


def run_train_step(args: argparse.Namespace) -> dict[str, Any]:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from networks.vit_seg_modeling import CONFIGS as CONFIGS_ViT_seg
    from networks.vit_seg_modeling import VisionTransformer as ViT_seg

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false.")

    dataset_root = Path(args.dataset_root)
    list_dir = Path(args.list_dir) if args.list_dir else None
    model_path = Path(args.model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Pretrained weights not found: {model_path}")

    sample_path = resolve_training_sample(dataset_root, list_dir, args.sample)
    sample = np.load(sample_path)
    image = np.asarray(sample["image"], dtype=np.float32)
    label = np.asarray(sample["label"], dtype=np.int64)

    image_tensor = torch.from_numpy(image).unsqueeze(0).unsqueeze(0)
    label_tensor = torch.from_numpy(label).unsqueeze(0).unsqueeze(0).float()
    if tuple(image_tensor.shape[-2:]) != (args.img_size, args.img_size):
        image_tensor = F.interpolate(image_tensor, size=(args.img_size, args.img_size), mode="bilinear", align_corners=False)
        label_tensor = F.interpolate(label_tensor, size=(args.img_size, args.img_size), mode="nearest")
    label_tensor = label_tensor.squeeze(1).long().clamp(min=0, max=args.num_classes - 1)

    device = torch.device(args.device)
    image_tensor = image_tensor.to(device)
    label_tensor = label_tensor.to(device)

    config_vit = CONFIGS_ViT_seg[args.vit_name]
    config_vit.n_classes = args.num_classes
    config_vit.n_skip = args.n_skip
    if args.vit_name.find("R50") != -1:
        config_vit.patches.grid = (int(args.img_size / 16), int(args.img_size / 16))

    model = ViT_seg(config_vit, img_size=args.img_size, num_classes=config_vit.n_classes).to(device)
    weights = np.load(model_path)
    model.load_from(weights=weights)
    model.train()

    optimizer = torch.optim.SGD(model.parameters(), lr=args.learning_rate)
    tracked = next(parameter for parameter in model.parameters() if parameter.requires_grad)
    before = tracked.detach().flatten()[:128].clone()

    optimizer.zero_grad()
    logits = model(image_tensor)
    loss = F.cross_entropy(logits, label_tensor)
    loss.backward()
    optimizer.step()

    after = tracked.detach().flatten()[:128]
    delta = torch.mean(torch.abs(after - before)).cpu()

    return {
        "status": "ok",
        "sample": str(sample_path),
        "input_shape": list(image_tensor.shape),
        "label_shape": list(label_tensor.shape),
        "logits_shape": list(logits.shape),
        "loss": float(loss.detach().cpu()),
        "parameter_delta_mean_abs": float(delta),
        "model_path": str(model_path),
        "vit_name": args.vit_name,
        "device": str(device),
    }


def resolve_training_sample(dataset_root: Path, list_dir: Path | None, sample: str | None) -> Path:
    if sample:
        return resolve_sample_path(dataset_root, list_dir, sample)

    train_list = (list_dir or dataset_root / "lists") / "train.txt"
    candidates: list[Path] = []
    if train_list.exists():
        for line in train_list.read_text(encoding="utf-8").splitlines():
            entry = line.strip()
            if entry:
                candidates.append(dataset_root / f"{entry}.npz")
    else:
        candidates = sorted(dataset_root.glob("*.npz"))

    import numpy as np

    for candidate in candidates:
        if candidate.exists():
            label = np.load(candidate)["label"]
            if np.asarray(label).max() > 0:
                return candidate
    return resolve_sample_path(dataset_root, list_dir, None)


if __name__ == "__main__":
    raise SystemExit(main())
