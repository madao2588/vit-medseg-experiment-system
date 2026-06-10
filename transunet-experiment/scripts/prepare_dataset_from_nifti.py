from __future__ import annotations

import argparse
import importlib.util
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


KNOWN_SUFFIXES = (".nii.gz", ".nii", ".mha", ".mhd")


@dataclass(frozen=True)
class CasePair:
    case_id: str
    image_path: Path
    label_path: Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare public NIfTI data into TransUNet npz/h5 format.")
    parser.add_argument("--image-dir", required=True, help="Directory containing labeled training images")
    parser.add_argument("--label-dir", required=True, help="Directory containing labeled training labels")
    parser.add_argument("--test-image-dir", help="Optional directory containing unlabeled test images")
    parser.add_argument("--out-root", required=True, help="Output dataset root, for example data/MyDataset")
    parser.add_argument("--train-cases", type=int, required=True, help="Number of paired cases assigned to train")
    parser.add_argument("--val-cases", type=int, help="Number of paired cases assigned to validation")
    parser.add_argument(
        "--validation-case-ids",
        nargs="*",
        help="Explicit validation case ids, for example la_016 la_024 la_010 la_026.",
    )
    parser.add_argument("--validation-case-file", help="Optional text file with one validation case id per line.")
    parser.add_argument("--seed", type=int, default=2026, help="Split random seed")
    parser.add_argument("--img-size", type=int, default=224, help="Output 2D slice size")
    parser.add_argument("--normalization", choices=["max", "percentile"], default="max", help="Intensity normalization")
    parser.add_argument("--include-empty-slices", action="store_true", help="Keep slices with empty labels in train npz")
    parser.add_argument("--dry-run", action="store_true", help="Only pair files and report the split")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    report = plan_or_prepare(args)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print_human_report(report)
    return 1 if report["status"] == "error" else 0


def plan_or_prepare(args: argparse.Namespace) -> dict[str, Any]:
    image_dir = Path(args.image_dir)
    label_dir = Path(args.label_dir)
    out_root = Path(args.out_root)
    pairs, missing_labels = pair_cases(image_dir, label_dir)
    validation_case_ids = load_validation_case_ids(args)
    split_report = split_cases(pairs, args.train_cases, args.val_cases, args.seed, validation_case_ids)
    unlabeled_tests = collect_nifti_files(Path(args.test_image_dir)) if args.test_image_dir else []

    report: dict[str, Any] = {
        "status": "planned" if args.dry_run else "converted",
        "image_dir": str(image_dir),
        "label_dir": str(label_dir),
        "out_root": str(out_root),
        "paired_cases": len(pairs),
        "missing_labels": missing_labels,
        "train_cases": len(split_report["train"]),
        "validation_cases": len(split_report["validation"]),
        "unlabeled_test_images": len(unlabeled_tests),
        "seed": args.seed,
        "img_size": args.img_size,
        "normalization": args.normalization,
        "train_case_ids": [pair.case_id for pair in split_report["train"]],
        "validation_case_ids": [pair.case_id for pair in split_report["validation"]],
        "explicit_validation_case_ids": validation_case_ids,
    }

    errors = validate_plan(args, pairs, split_report)
    if errors:
        report["status"] = "error"
        report["errors"] = errors
        return report

    if args.dry_run:
        report["dependencies"] = dependency_status()
        return report

    missing_deps = [name for name, present in dependency_status().items() if not present]
    if missing_deps:
        report["status"] = "error"
        report["errors"] = [f"Missing conversion dependencies: {', '.join(missing_deps)}"]
        return report

    conversion_report = convert_cases(
        split_report["train"],
        split_report["validation"],
        out_root=out_root,
        img_size=args.img_size,
        normalization=args.normalization,
        include_empty_slices=args.include_empty_slices,
    )
    report.update(conversion_report)
    return report


def pair_cases(image_dir: Path, label_dir: Path) -> tuple[list[CasePair], list[str]]:
    image_files = collect_nifti_files(image_dir)
    label_files = {normalize_case_id(path): path for path in collect_nifti_files(label_dir)}
    pairs: list[CasePair] = []
    missing_labels: list[str] = []
    for image_path in image_files:
        case_id = normalize_case_id(image_path)
        label_path = label_files.get(case_id)
        if label_path is None:
            missing_labels.append(case_id)
            continue
        pairs.append(CasePair(case_id=safe_case_id(case_id), image_path=image_path, label_path=label_path))
    pairs.sort(key=lambda pair: pair.case_id)
    return pairs, missing_labels


def load_validation_case_ids(args: argparse.Namespace) -> list[str]:
    case_ids = list(args.validation_case_ids or [])
    if args.validation_case_file:
        source = Path(args.validation_case_file)
        if source.exists():
            case_ids.extend(line.strip() for line in source.read_text(encoding="utf-8").splitlines())
        else:
            case_ids.append(f"__missing_file__:{source}")
    return [safe_case_id(case_id) for case_id in case_ids if case_id.strip()]


def split_cases(
    pairs: list[CasePair],
    train_cases: int,
    val_cases: int | None,
    seed: int,
    validation_case_ids: list[str] | None = None,
) -> dict[str, list[CasePair]]:
    if validation_case_ids:
        validation_id_set = set(validation_case_ids)
        validation = [pair for pair in pairs if pair.case_id in validation_id_set]
        train = [pair for pair in pairs if pair.case_id not in validation_id_set]
        return {"train": train[:train_cases], "validation": validation}

    shuffled = list(pairs)
    random.Random(seed).shuffle(shuffled)
    val_count = len(shuffled) - train_cases if val_cases is None else val_cases
    train = shuffled[:train_cases]
    validation = shuffled[train_cases : train_cases + val_count]
    return {"train": train, "validation": validation}


def validate_plan(args: argparse.Namespace, pairs: list[CasePair], split_report: dict[str, list[CasePair]]) -> list[str]:
    errors: list[str] = []
    if args.train_cases < 1:
        errors.append("train-cases must be positive")
    if args.val_cases is not None and args.val_cases < 1:
        errors.append("val-cases must be positive when provided")
    if args.img_size < 8:
        errors.append("img-size must be at least 8")
    if not pairs:
        errors.append("no paired image/label cases found")
    if len(split_report["train"]) != args.train_cases:
        errors.append(f"requested {args.train_cases} train cases but found {len(split_report['train'])}")
    if getattr(args, "validation_case_ids", None) or getattr(args, "validation_case_file", None):
        requested_ids = set(load_validation_case_ids(args))
        found_ids = {pair.case_id for pair in split_report["validation"]}
        missing_ids = sorted(requested_ids - found_ids)
        if missing_ids:
            errors.append(f"explicit validation case ids not found: {missing_ids}")
        requested_val = len(requested_ids)
    else:
        requested_val = len(pairs) - args.train_cases if args.val_cases is None else args.val_cases
    if len(split_report["validation"]) != requested_val:
        errors.append(f"requested {requested_val} validation cases but found {len(split_report['validation'])}")
    return errors


def convert_cases(
    train_pairs: list[CasePair],
    validation_pairs: list[CasePair],
    out_root: Path,
    img_size: int,
    normalization: str,
    include_empty_slices: bool,
) -> dict[str, Any]:
    import h5py
    import SimpleITK as sitk
    from scipy.ndimage import zoom

    list_dir = out_root / "lists"
    out_root.mkdir(parents=True, exist_ok=True)
    list_dir.mkdir(parents=True, exist_ok=True)

    train_entries: list[str] = []
    skipped_empty_slices = 0
    for pair in train_pairs:
        image, label = read_nifti_pair(pair, sitk)
        image = normalize_image(image, normalization)
        label = (label > 0).astype(np.uint8)
        image = resize_volume(image, img_size, zoom, order=3)
        label = resize_volume(label, img_size, zoom, order=0).astype(np.uint8)
        for slice_idx in range(image.shape[0]):
            if not include_empty_slices and int(label[slice_idx].sum()) == 0:
                skipped_empty_slices += 1
                continue
            entry = f"{pair.case_id}_slice{slice_idx + 1:03d}"
            np.savez_compressed(out_root / f"{entry}.npz", image=image[slice_idx], label=label[slice_idx])
            train_entries.append(entry)

    validation_entries: list[str] = []
    for pair in validation_pairs:
        image, label = read_nifti_pair(pair, sitk)
        image = normalize_image(image, normalization)
        label = (label > 0).astype(np.uint8)
        image = resize_volume(image, img_size, zoom, order=3)
        label = resize_volume(label, img_size, zoom, order=0).astype(np.uint8)
        with h5py.File(out_root / f"{pair.case_id}.npy.h5", "w") as h5_file:
            h5_file.create_dataset("image", data=image.astype(np.float32))
            h5_file.create_dataset("label", data=label.astype(np.uint8))
        validation_entries.append(pair.case_id)

    (list_dir / "train.txt").write_text("\n".join(train_entries) + "\n", encoding="utf-8")
    (list_dir / "test_vol.txt").write_text("\n".join(validation_entries) + "\n", encoding="utf-8")
    manifest = {
        "train_entries": len(train_entries),
        "validation_entries": len(validation_entries),
        "skipped_empty_slices": skipped_empty_slices,
        "normalization": normalization,
        "img_size": img_size,
    }
    (out_root / "prepare_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {
        "train_slices": len(train_entries),
        "validation_volumes": len(validation_entries),
        "skipped_empty_slices": skipped_empty_slices,
        "list_dir": str(list_dir),
    }


def read_nifti_pair(pair: CasePair, sitk_module: Any) -> tuple[np.ndarray, np.ndarray]:
    image = sitk_module.GetArrayFromImage(sitk_module.ReadImage(str(pair.image_path))).astype(np.float32)
    label = sitk_module.GetArrayFromImage(sitk_module.ReadImage(str(pair.label_path)))
    if image.shape != label.shape:
        raise ValueError(f"{pair.case_id}: image/label shape mismatch {image.shape} != {label.shape}")
    if image.ndim != 3:
        raise ValueError(f"{pair.case_id}: expected 3D NIfTI volume, found shape {image.shape}")
    return image, label


def normalize_image(image: np.ndarray, mode: str) -> np.ndarray:
    image = image.astype(np.float32)
    if mode == "percentile":
        lower, upper = np.percentile(image, [1, 99])
        if upper > lower:
            image = np.clip(image, lower, upper)
            image = (image - lower) / (upper - lower)
            return image.astype(np.float32)
    maximum = float(np.max(image))
    if maximum > 1.0:
        image = image / maximum
    return np.clip(image, 0.0, 1.0).astype(np.float32)


def resize_volume(volume: np.ndarray, img_size: int, zoom_func: Any, order: int) -> np.ndarray:
    if volume.shape[1:] == (img_size, img_size):
        return volume
    y_scale = img_size / volume.shape[1]
    x_scale = img_size / volume.shape[2]
    return zoom_func(volume, (1, y_scale, x_scale), order=order)


def collect_nifti_files(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    files = [
        path
        for path in directory.iterdir()
        if path.is_file() and has_known_suffix(path) and not path.name.startswith("._")
    ]
    return sorted(files, key=lambda path: normalize_case_id(path))


def has_known_suffix(path: Path) -> bool:
    name = path.name.lower()
    return any(name.endswith(suffix) for suffix in KNOWN_SUFFIXES)


def normalize_case_id(path: Path) -> str:
    name = path.name
    lower = name.lower()
    for suffix in KNOWN_SUFFIXES:
        if lower.endswith(suffix):
            name = name[: -len(suffix)]
            break
    else:
        name = path.stem
    if name.endswith("_seg"):
        name = name[: -len("_seg")]
    return name


def safe_case_id(case_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", case_id).strip("_")
    return cleaned or "case"


def dependency_status() -> dict[str, bool]:
    return {
        "SimpleITK": importlib.util.find_spec("SimpleITK") is not None,
        "h5py": importlib.util.find_spec("h5py") is not None,
        "scipy": importlib.util.find_spec("scipy") is not None,
    }


def print_human_report(report: dict[str, Any]) -> None:
    print(f"Status: {report['status']}")
    print(f"Paired cases: {report['paired_cases']}")
    print(f"Train cases: {report['train_cases']}")
    print(f"Validation cases: {report['validation_cases']}")
    if report["missing_labels"]:
        print(f"Missing labels: {report['missing_labels']}")
    if "errors" in report:
        print(f"Errors: {report['errors']}")
    if "train_slices" in report:
        print(f"Train slices: {report['train_slices']}")
        print(f"Validation volumes: {report['validation_volumes']}")


if __name__ == "__main__":
    raise SystemExit(main())
