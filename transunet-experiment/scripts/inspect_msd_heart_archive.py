from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


EXPECTED_VALIDATION_CASES = ["la_016", "la_024", "la_010", "la_026"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inspect an MSD Task02 Heart tar archive without extracting it.")
    parser.add_argument("--archive", required=True, help="Path to Task02_Heart.tar.")
    parser.add_argument("--output", help="Optional JSON manifest output path.")
    parser.add_argument("--hash", action="store_true", help="Compute SHA256 for the archive.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    archive = Path(args.archive)
    manifest = inspect_archive(archive, compute_hash=args.hash)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote MSD Heart manifest: {output}")
    else:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 1 if manifest["status"] != "ok" else 0


def inspect_archive(archive: Path, compute_hash: bool = False) -> dict[str, Any]:
    if not archive.exists():
        return {"status": "error", "error": f"archive not found: {archive}"}

    with tarfile.open(archive) as tar:
        members = [member.name for member in tar.getmembers() if member.isfile()]
        dataset_json = read_dataset_json(tar)

    images_tr = collect_case_ids(members, "Task02_Heart/imagesTr/")
    labels_tr = collect_case_ids(members, "Task02_Heart/labelsTr/")
    images_ts = collect_case_ids(members, "Task02_Heart/imagesTs/")
    paired = sorted(set(images_tr) & set(labels_tr))
    missing_labels = sorted(set(images_tr) - set(labels_tr))
    missing_images = sorted(set(labels_tr) - set(images_tr))
    missing_validation = sorted(set(EXPECTED_VALIDATION_CASES) - set(paired))

    manifest: dict[str, Any] = {
        "status": "ok" if not missing_labels and not missing_images and not missing_validation else "warning",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "archive": str(archive),
        "archive_size_bytes": archive.stat().st_size,
        "imagesTr_count": len(images_tr),
        "labelsTr_count": len(labels_tr),
        "imagesTs_count": len(images_ts),
        "paired_training_cases": len(paired),
        "training_case_ids": paired,
        "test_case_ids": images_ts,
        "expected_validation_case_ids": EXPECTED_VALIDATION_CASES,
        "missing_validation_case_ids": missing_validation,
        "missing_labels": missing_labels,
        "missing_images": missing_images,
        "dataset_json": dataset_json,
    }
    if compute_hash:
        manifest["sha256"] = sha256(archive)
    return manifest


def read_dataset_json(tar: tarfile.TarFile) -> dict[str, Any]:
    try:
        member = tar.getmember("Task02_Heart/dataset.json")
    except KeyError:
        return {}
    handle = tar.extractfile(member)
    if handle is None:
        return {}
    return json.loads(handle.read().decode("utf-8"))


def collect_case_ids(members: list[str], prefix: str) -> list[str]:
    case_ids = []
    for member in members:
        name = Path(member).name
        if not member.startswith(prefix) or name.startswith("._") or not name.endswith(".nii.gz"):
            continue
        case_ids.append(name[: -len(".nii.gz")])
    return sorted(case_ids)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
