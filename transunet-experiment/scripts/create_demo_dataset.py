from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create a tiny TransUNet-style demo dataset.")
    parser.add_argument("--root", required=True, help="Dataset root, for example data/MyDataset")
    parser.add_argument("--train-cases", type=int, default=2, help="Number of synthetic train cases")
    parser.add_argument("--val-cases", type=int, default=1, help="Number of synthetic validation volumes")
    parser.add_argument("--slices-per-case", type=int, default=3, help="Synthetic slices per case")
    parser.add_argument("--image-size", type=int, default=224, help="Height and width for synthetic slices")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.train_cases < 1 or args.val_cases < 1 or args.slices_per_case < 1:
        raise ValueError("train-cases, val-cases, and slices-per-case must all be positive")
    if args.image_size < 8:
        raise ValueError("image-size must be at least 8")

    root = Path(args.root)
    list_dir = root / "lists"
    root.mkdir(parents=True, exist_ok=True)
    list_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    train_entries: list[str] = []
    for case_idx in range(1, args.train_cases + 1):
        case_name = f"case{case_idx:03d}"
        for slice_idx in range(1, args.slices_per_case + 1):
            entry = f"{case_name}_slice{slice_idx:03d}"
            image, label = make_slice(case_idx, slice_idx, args.image_size, rng)
            np.savez_compressed(root / f"{entry}.npz", image=image, label=label)
            train_entries.append(entry)

    val_entries: list[str] = []
    h5py_available = importlib.util.find_spec("h5py") is not None
    h5_written = False
    h5_warning = None
    for offset in range(1, args.val_cases + 1):
        case_idx = args.train_cases + offset
        case_name = f"case{case_idx:03d}"
        volume_images = []
        volume_labels = []
        for slice_idx in range(1, args.slices_per_case + 1):
            image, label = make_slice(case_idx, slice_idx, args.image_size, rng)
            volume_images.append(image)
            volume_labels.append(label)
        image_volume = np.stack(volume_images).astype(np.float32)
        label_volume = np.stack(volume_labels).astype(np.uint8)
        val_entries.append(case_name)

        if h5py_available:
            import h5py

            with h5py.File(root / f"{case_name}.npy.h5", "w") as h5_file:
                h5_file.create_dataset("image", data=image_volume)
                h5_file.create_dataset("label", data=label_volume)
            h5_written = True
        else:
            np.savez_compressed(root / f"{case_name}.volume.npz", image=image_volume, label=label_volume)
            h5_warning = (
                "h5py is not installed in this Python environment; wrote .volume.npz fallback instead "
                "of TransUNet validation .npy.h5 files."
            )

    (list_dir / "train.txt").write_text("\n".join(train_entries) + "\n", encoding="utf-8")
    (list_dir / "test_vol.txt").write_text("\n".join(val_entries) + "\n", encoding="utf-8")

    manifest = {
        "format": "transunet-demo",
        "root": str(root),
        "train_entries": len(train_entries),
        "test_vol_entries": len(val_entries),
        "image_size": args.image_size,
        "slices_per_case": args.slices_per_case,
        "h5py_available": h5py_available,
        "h5_written": h5_written,
        "warning": h5_warning,
    }
    (root / "data_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"Demo dataset written: {root}")
    print(f"Train slices: {len(train_entries)}")
    print(f"Validation volumes: {len(val_entries)}")
    if h5_warning:
        print(f"Warning: {h5_warning}")
    return 0


def make_slice(case_idx: int, slice_idx: int, size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.ogrid[:size, :size]
    center_x = size / 2 + ((case_idx % 3) - 1) * size * 0.08
    center_y = size / 2 + ((slice_idx % 3) - 1) * size * 0.06
    radius_x = size * (0.18 + 0.015 * (case_idx % 5))
    radius_y = size * (0.16 + 0.02 * (slice_idx % 4))
    label = (((xx - center_x) / radius_x) ** 2 + ((yy - center_y) / radius_y) ** 2 <= 1.0).astype(np.uint8)

    image = rng.normal(loc=0.08, scale=0.02, size=(size, size)).astype(np.float32)
    image += label.astype(np.float32) * (0.65 + 0.03 * (slice_idx % 4))
    image += np.linspace(0, 0.12, size, dtype=np.float32)[None, :]
    image = np.clip(image, 0.0, 1.0).astype(np.float32)
    return image, label


if __name__ == "__main__":
    raise SystemExit(main())
