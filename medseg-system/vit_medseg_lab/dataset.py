from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True, slots=True)
class CaseRecord:
    case_id: str
    image_path: Path
    mask_path: Path

    def to_dict(self) -> dict[str, str]:
        data = asdict(self)
        data["image_path"] = str(self.image_path)
        data["mask_path"] = str(self.mask_path)
        return data


def case_id_from_path(path: str | Path) -> str:
    name = Path(path).name
    if name.endswith(".nii.gz"):
        return name[: -len(".nii.gz")]
    return Path(name).stem


def _file_map(directory: str | Path) -> dict[str, Path]:
    root = Path(directory)
    if not root.exists():
        raise FileNotFoundError(f"Directory does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Expected directory: {root}")

    mapping: dict[str, Path] = {}
    for path in sorted(item for item in root.iterdir() if item.is_file()):
        case_id = case_id_from_path(path)
        if case_id in mapping:
            raise ValueError(f"Duplicate case id '{case_id}' in {root}")
        mapping[case_id] = path
    return mapping


def build_manifest(image_dir: str | Path, mask_dir: str | Path) -> list[CaseRecord]:
    images = _file_map(image_dir)
    masks = _file_map(mask_dir)
    missing_masks = sorted(set(images) - set(masks))
    missing_images = sorted(set(masks) - set(images))
    if missing_masks or missing_images:
        details = []
        if missing_masks:
            details.append(f"missing masks: {', '.join(missing_masks[:10])}")
        if missing_images:
            details.append(f"missing images: {', '.join(missing_images[:10])}")
        raise ValueError("; ".join(details))

    return [
        CaseRecord(case_id=case_id, image_path=images[case_id], mask_path=masks[case_id])
        for case_id in sorted(images)
    ]


def split_cases(
    manifest: Iterable[CaseRecord],
    train_ratio: float = 0.8,
    seed: int = 2026,
) -> dict[str, list[str]]:
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be between 0 and 1")

    case_ids = [record.case_id for record in manifest]
    rng = random.Random(seed)
    shuffled = case_ids[:]
    rng.shuffle(shuffled)
    train_count = int(len(shuffled) * train_ratio)
    return {
        "train": shuffled[:train_count],
        "val": shuffled[train_count:],
    }


def write_manifest(records: Iterable[CaseRecord], path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = [record.to_dict() for record in records]
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
