from __future__ import annotations

import json
from pathlib import Path


def load_dataset_config(config_path: str | Path | None = None) -> dict[str, dict[str, object]]:
    path = Path(config_path) if config_path else Path(__file__).resolve().parents[1] / "configs" / "mydataset.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    required = {"num_classes", "root_path", "list_dir"}
    for name, config in data.items():
        missing = required - set(config)
        if missing:
            raise ValueError(f"{name} is missing required keys: {sorted(missing)}")
    return data


dataset_config = load_dataset_config()
