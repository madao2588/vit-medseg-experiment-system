from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


API_BASE = "https://repo-prod.prod.sagebase.org/repo/v1"
SYNAPSE_URL = "https://www.synapse.org/Synapse:"

SOURCE_PROJECT = {
    "name": "Multi-Atlas Labeling Beyond the Cranial Vault",
    "entity_id": "syn3193805",
    "url": f"{SYNAPSE_URL}syn3193805",
}

FOLDERS = [
    {
        "key": "averaged_training_images",
        "paper_dir": "averaged-training-images",
        "entity_id": "syn10285054",
        "expected_count_from_paper": 83,
        "role": "labeled training images",
    },
    {
        "key": "averaged_training_labels",
        "paper_dir": "averaged-training-labels",
        "entity_id": "syn10285076",
        "expected_count_from_paper": 83,
        "role": "labeled training masks",
    },
    {
        "key": "averaged_testing_images",
        "paper_dir": "averaged-testing-images",
        "entity_id": "syn10284975",
        "expected_count_from_paper": 72,
        "role": "unlabeled testing images",
    },
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fetch the public Synapse entity manifest that matches the thesis MyDataset folders."
    )
    parser.add_argument(
        "--output",
        default="data_sources/synapse_mydataset_manifest.json",
        help="Manifest JSON output path.",
    )
    parser.add_argument(
        "--commands-output",
        help="Optional PowerShell file containing Synapse CLI download commands.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    manifest = build_manifest()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote Synapse manifest: {output}")

    if args.commands_output:
        commands = render_synapse_cli_commands(manifest)
        commands_output = Path(args.commands_output)
        commands_output.parent.mkdir(parents=True, exist_ok=True)
        commands_output.write_text(commands, encoding="utf-8")
        print(f"Wrote Synapse CLI commands: {commands_output}")
    return 0


def build_manifest() -> dict[str, Any]:
    folders = []
    for folder in FOLDERS:
        entity = get_json(f"/entity/{folder['entity_id']}")
        children, total_child_count = list_children(folder["entity_id"])
        folders.append(
            {
                **folder,
                "synapse_name": entity.get("name", folder["paper_dir"]),
                "parent_id": entity.get("parentId"),
                "url": f"{SYNAPSE_URL}{folder['entity_id']}",
                "total_child_count": total_child_count,
                "children": children,
            }
        )

    folder_by_key = {folder["key"]: folder for folder in folders}
    pairing = build_pairing_report(
        folder_by_key["averaged_training_images"]["children"],
        folder_by_key["averaged_training_labels"]["children"],
    )

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_project": SOURCE_PROJECT,
        "paper_dataset_name": "MyDataset",
        "paper_local_dirs": [
            "data/MyDataset/averaged-training-images",
            "data/MyDataset/averaged-training-labels",
            "data/MyDataset/averaged-testing-images",
        ],
        "paper_split": {
            "labeled_image_volumes": 83,
            "labeled_label_volumes": 83,
            "unlabeled_test_volumes": 72,
            "train_cases": 66,
            "validation_cases": 17,
            "foreground_train_slices": 704,
            "seed": 2026,
        },
        "folders": folders,
        "training_pairing": pairing,
        "download_note": (
            "File metadata is public through the Synapse REST API. File download may require a Synapse "
            "account, project access, and acceptance of the data terms."
        ),
    }


def list_children(parent_id: str) -> tuple[list[dict[str, Any]], int | None]:
    children: list[dict[str, Any]] = []
    total_child_count: int | None = None
    next_page_token: str | None = None

    while True:
        payload: dict[str, Any] = {
            "parentId": parent_id,
            "includeTypes": ["file"],
            "sortBy": "NAME",
            "sortDirection": "ASC",
            "includeTotalChildCount": True,
        }
        if next_page_token:
            payload["nextPageToken"] = next_page_token

        page = post_json("/entity/children", payload)
        total_child_count = page.get("totalChildCount", total_child_count)
        for item in page.get("page", []):
            children.append(
                {
                    "name": item["name"],
                    "entity_id": item["id"],
                    "url": f"{SYNAPSE_URL}{item['id']}",
                    "version_number": item.get("versionNumber"),
                }
            )

        next_page_token = page.get("nextPageToken")
        if not next_page_token:
            break

    return children, total_child_count


def build_pairing_report(images: list[dict[str, Any]], labels: list[dict[str, Any]]) -> dict[str, Any]:
    image_case_ids = {case_id_from_training_image(item["name"]): item["name"] for item in images}
    label_case_ids = {case_id_from_training_label(item["name"]): item["name"] for item in labels}
    paired_case_ids = sorted(set(image_case_ids) & set(label_case_ids))
    missing_labels = sorted(set(image_case_ids) - set(label_case_ids))
    missing_images = sorted(set(label_case_ids) - set(image_case_ids))
    return {
        "image_count": len(images),
        "label_count": len(labels),
        "paired_case_count": len(paired_case_ids),
        "missing_labels": missing_labels,
        "missing_images": missing_images,
        "sample_paired_case_ids": paired_case_ids[:10],
    }


def case_id_from_training_image(name: str) -> str:
    return strip_suffix(name, "_avg.nii.gz")


def case_id_from_training_label(name: str) -> str:
    return strip_suffix(name, "_avg_seg.nii.gz")


def strip_suffix(value: str, suffix: str) -> str:
    return value[: -len(suffix)] if value.endswith(suffix) else value


def get_json(path: str) -> dict[str, Any]:
    request = urllib.request.Request(f"{API_BASE}{path}", headers={"Accept": "application/json"})
    return read_json(request)


def post_json(path: str, payload: dict[str, Any]) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        f"{API_BASE}{path}",
        data=data,
        headers={"Accept": "application/json", "Content-Type": "application/json"},
        method="POST",
    )
    return read_json(request)


def read_json(request: urllib.request.Request) -> dict[str, Any]:
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Synapse API request failed: {error.code} {detail}") from error


def render_synapse_cli_commands(manifest: dict[str, Any]) -> str:
    lines = [
        "# Requires Synapse CLI: pip install synapseclient",
        "# Login first: synapse login",
        "$ErrorActionPreference = 'Stop'",
        "New-Item -ItemType Directory -Force -Path data/MyDataset/raw | Out-Null",
    ]
    for folder in manifest["folders"]:
        destination = f"data/MyDataset/raw/{folder['paper_dir']}"
        lines.append(f"synapse get -r {folder['entity_id']} --downloadLocation {destination}")
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
