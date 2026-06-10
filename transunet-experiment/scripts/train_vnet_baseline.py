from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a V-Net style baseline on prepared Synapse slices.")
    parser.add_argument("--dataset-root", required=True, help="Prepared dataset root containing train .npz files.")
    parser.add_argument("--list-dir", required=True, help="Directory containing train.txt.")
    parser.add_argument("--num-classes", type=int, default=9, help="Number of segmentation classes.")
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"], help="Training device.")
    parser.add_argument("--max-epochs", type=int, default=50, help="Maximum training epochs.")
    parser.add_argument("--train-slice-limit", type=int, default=1000, help="Use only the first N training slices.")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size.")
    parser.add_argument("--base-lr", type=float, default=0.001, help="Learning rate.")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed.")
    parser.add_argument("--img-size", type=int, default=224, help="Training image size.")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader worker count.")
    parser.add_argument("--checkpoint-interval", type=int, default=1, help="Save a checkpoint every N epochs.")
    parser.add_argument("--progress-interval", type=int, default=10, help="Write progress every N optimizer steps.")
    parser.add_argument(
        "--snapshot-path",
        default="../../work/training_runs/vnet_baseline_official_synapse_configured",
        help="Output directory for logs and checkpoints.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate paths and arguments without importing torch.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    train_items = _load_train_items(Path(args.list_dir), Path(args.dataset_root))
    selected_count = min(max(args.train_slice_limit, 1), len(train_items))
    snapshot_path = Path(args.snapshot_path)

    print("model: vnet_baseline")
    print("dataset_root:", args.dataset_root)
    print("list_dir:", args.list_dir)
    print("available_train_slices:", len(train_items))
    print("train_slice_limit:", selected_count)
    print("max_epochs:", args.max_epochs)
    print("batch_size:", args.batch_size)
    print("device:", args.device)
    print("num_classes:", args.num_classes)
    print("snapshot_path:", snapshot_path)

    if args.dry_run:
        print("Dry run complete. The baseline command is valid; real training was not started.")
        return 0

    _run_training(args, train_items[:selected_count], snapshot_path)
    return 0


def _load_train_items(list_dir: Path, dataset_root: Path) -> list[Path]:
    train_list = list_dir / "train.txt"
    if not train_list.exists():
        raise FileNotFoundError(f"train list not found: {train_list}")
    items: list[Path] = []
    for raw_line in train_list.read_text(encoding="utf-8").splitlines():
        name = raw_line.strip()
        if not name:
            continue
        path = dataset_root / f"{name}.npz"
        if not path.exists():
            raise FileNotFoundError(f"training slice not found: {path}")
        items.append(path)
    if not items:
        raise ValueError(f"No training slices found in {train_list}")
    return items


def _run_training(args: argparse.Namespace, train_items: list[Path], snapshot_path: Path) -> None:
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
    from networks.vnet_slice import VNetSliceBaseline

    class SliceDataset(Dataset):
        def __init__(self, items: list[Path], img_size: int) -> None:
            self.items = items
            self.img_size = img_size

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
            data = np.load(self.items[index])
            image = torch.from_numpy(data["image"].astype("float32")).unsqueeze(0)
            label = torch.from_numpy(data["label"].astype("int64"))
            image = _resize_image(image, self.img_size)
            label = _resize_label(label, self.img_size)
            image = (image - image.mean()) / (image.std().clamp_min(1e-6))
            return {"image": image, "label": label}

    def multiclass_dice_loss(logits: torch.Tensor, labels: torch.Tensor, num_classes: int) -> torch.Tensor:
        probs = torch.softmax(logits, dim=1)
        target = F.one_hot(labels.clamp_min(0), num_classes=num_classes).permute(0, 3, 1, 2).float()
        dims = (0, 2, 3)
        intersection = torch.sum(probs * target, dims)
        denominator = torch.sum(probs + target, dims).clamp_min(1e-6)
        dice = (2.0 * intersection + 1e-5) / (denominator + 1e-5)
        return 1.0 - dice.mean()

    def write_progress(event: dict[str, object]) -> None:
        payload = dict(event)
        payload.setdefault("time", time.strftime("%Y-%m-%d %H:%M:%S"))
        with (snapshot_path / "progress.jsonl").open("a", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, sort_keys=True)
            handle.write("\n")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false.")
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.manual_seed(args.seed)

    snapshot_path.mkdir(parents=True, exist_ok=True)
    (snapshot_path / "progress.jsonl").write_text("", encoding="utf-8")
    log_path = snapshot_path / "log.txt"
    dataset = SliceDataset(train_items, args.img_size)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    model = VNetSliceBaseline(args.num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.base_lr)
    ce_loss = nn.CrossEntropyLoss()
    max_iterations = args.max_epochs * len(loader)
    iteration = 0
    start_time = time.time()

    _append_log(log_path, f"{len(loader)} iterations per epoch. {max_iterations} max iterations")
    write_progress(
        {
            "event": "start",
            "epoch": 0,
            "max_epochs": args.max_epochs,
            "iteration": 0,
            "max_iterations": max_iterations,
            "steps_per_epoch": len(loader),
            "device": str(device),
            "model": "vnet_baseline",
        }
    )

    for epoch in range(args.max_epochs):
        model.train()
        for batch in loader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)
            logits = model(images)
            loss_ce = ce_loss(logits, labels.long())
            loss_dice = multiclass_dice_loss(logits, labels.long(), args.num_classes)
            loss = 0.5 * loss_ce + 0.5 * loss_dice
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            iteration += 1
            line = (
                f"iteration {iteration} : loss : {loss.item():.6f}, "
                f"loss_ce: {loss_ce.item():.6f}, loss_dice: {loss_dice.item():.6f}"
            )
            print(line, flush=True)
            _append_log(log_path, line)
            if iteration == 1 or iteration % max(1, args.progress_interval) == 0:
                write_progress(
                    {
                        "event": "iteration",
                        "epoch": epoch + 1,
                        "max_epochs": args.max_epochs,
                        "iteration": iteration,
                        "max_iterations": max_iterations,
                        "loss": float(loss.item()),
                        "loss_ce": float(loss_ce.item()),
                        "loss_dice": float(loss_dice.item()),
                        "elapsed_seconds": round(time.time() - start_time, 3),
                    }
                )
        if (epoch + 1) % max(1, args.checkpoint_interval) == 0 or epoch == args.max_epochs - 1:
            checkpoint_path = snapshot_path / f"epoch_{epoch}.pth"
            torch.save(model.state_dict(), checkpoint_path)
            _append_log(log_path, f"save model to {checkpoint_path}")
            write_progress(
                {
                    "event": "checkpoint",
                    "epoch": epoch + 1,
                    "iteration": iteration,
                    "max_iterations": max_iterations,
                    "path": str(checkpoint_path),
                }
            )

    write_progress(
        {
            "event": "finished",
            "iteration": iteration,
            "max_iterations": max_iterations,
            "elapsed_seconds": round(time.time() - start_time, 3),
        }
    )


def _resize_image(image, img_size: int):
    import torch.nn.functional as F

    if image.shape[-2:] == (img_size, img_size):
        return image
    resized = F.interpolate(image.unsqueeze(0), size=(img_size, img_size), mode="bilinear", align_corners=False)
    return resized.squeeze(0)


def _resize_label(label, img_size: int):
    import torch.nn.functional as F

    if label.shape[-2:] == (img_size, img_size):
        return label
    resized = F.interpolate(label.unsqueeze(0).unsqueeze(0).float(), size=(img_size, img_size), mode="nearest")
    return resized.squeeze(0).squeeze(0).long()


def _append_log(path: Path, line: str) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"[{time.strftime('%H:%M:%S')}] {line}\n")


if __name__ == "__main__":
    raise SystemExit(main())
