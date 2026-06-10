from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inspect a TransUNet MyDataset/Synapse-style dataset.")
    parser.add_argument("--root", required=True, help="Dataset root containing .npz slices and .npy.h5 volumes")
    parser.add_argument("--list-dir", required=True, help="Directory containing train.txt and test_vol.txt")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    parser.add_argument("--strict", action="store_true", help="Fail if validation volumes are not real .npy.h5 files")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    report = inspect_dataset(Path(args.root), Path(args.list_dir), strict=args.strict)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print_human_report(report)
    return 1 if report["status"] == "error" else 0


def inspect_dataset(root: Path, list_dir: Path, strict: bool = False) -> dict[str, Any]:
    h5py_available = importlib.util.find_spec("h5py") is not None
    train_entries = read_list(list_dir / "train.txt")
    test_entries = read_list(list_dir / "test_vol.txt")

    missing_train_npz: list[str] = []
    invalid_train_npz: list[str] = []
    for entry in train_entries:
        path = root / f"{entry}.npz"
        if not path.exists():
            missing_train_npz.append(entry)
            continue
        invalid_reason = validate_npz(path, expected_ndim=2)
        if invalid_reason:
            invalid_train_npz.append(f"{entry}: {invalid_reason}")

    missing_test_h5: list[str] = []
    invalid_test_h5: list[str] = []
    fallback_test_npz: list[str] = []
    warnings: list[str] = []
    for entry in test_entries:
        h5_path = root / f"{entry}.npy.h5"
        fallback_path = root / f"{entry}.volume.npz"
        if h5_path.exists():
            if h5py_available:
                invalid_reason = validate_h5(h5_path)
                if invalid_reason:
                    invalid_test_h5.append(f"{entry}: {invalid_reason}")
            else:
                warnings.append(f"{entry}: h5py is not installed, so .npy.h5 contents were not opened")
        elif fallback_path.exists() and not strict:
            fallback_test_npz.append(entry)
            warnings.append(f"{entry}: using .volume.npz fallback because .npy.h5 is absent")
        else:
            missing_test_h5.append(entry)

    if not h5py_available:
        warnings.append("h5py is not installed in this Python environment")
    if strict and fallback_test_npz:
        missing_test_h5.extend(fallback_test_npz)

    has_errors = bool(missing_train_npz or invalid_train_npz or missing_test_h5 or invalid_test_h5)
    status = "error" if has_errors else ("warning" if warnings else "ok")
    return {
        "root": str(root),
        "list_dir": str(list_dir),
        "train_entries": len(train_entries),
        "test_vol_entries": len(test_entries),
        "missing_train_npz": missing_train_npz,
        "invalid_train_npz": invalid_train_npz,
        "missing_test_h5": missing_test_h5,
        "invalid_test_h5": invalid_test_h5,
        "fallback_test_npz": fallback_test_npz,
        "h5py_available": h5py_available,
        "warnings": warnings,
        "status": status,
    }


def read_list(path: Path) -> list[str]:
    if not path.exists():
        return []
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def validate_npz(path: Path, expected_ndim: int) -> str | None:
    try:
        with np.load(path) as data:
            if "image" not in data or "label" not in data:
                return "missing image or label array"
            image = data["image"]
            label = data["label"]
            if image.shape != label.shape:
                return f"image/label shape mismatch: {image.shape} != {label.shape}"
            if image.ndim != expected_ndim:
                return f"expected {expected_ndim} dimensions, found {image.ndim}"
    except Exception as exc:  # noqa: BLE001 - report corrupted data files without hiding the file name.
        return str(exc)
    return None


def validate_h5(path: Path) -> str | None:
    try:
        import h5py

        with h5py.File(path, "r") as data:
            if "image" not in data or "label" not in data:
                return "missing image or label dataset"
            if data["image"].shape != data["label"].shape:
                return f"image/label shape mismatch: {data['image'].shape} != {data['label'].shape}"
            if len(data["image"].shape) != 3:
                return f"expected 3D volume, found shape {data['image'].shape}"
    except Exception as exc:  # noqa: BLE001 - report corrupted data files without hiding the file name.
        return str(exc)
    return None


def print_human_report(report: dict[str, Any]) -> None:
    print(f"Dataset root: {report['root']}")
    print(f"List dir: {report['list_dir']}")
    print(f"Train entries: {report['train_entries']}")
    print(f"Validation entries: {report['test_vol_entries']}")
    print(f"Status: {report['status']}")
    for key in ["missing_train_npz", "invalid_train_npz", "missing_test_h5", "invalid_test_h5", "fallback_test_npz"]:
        if report[key]:
            print(f"{key}: {report[key]}")
    for warning in report["warnings"]:
        print(f"Warning: {warning}")


if __name__ == "__main__":
    raise SystemExit(main())
