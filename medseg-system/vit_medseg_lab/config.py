from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class ExperimentConfig:
    """Serializable configuration for a segmentation experiment."""

    project_name: str = "Medical Segmentation Experiment"
    version: str = "V1.0"
    seed: int = 2026
    model_name: str = "ECA-TransUNet_R50"
    image_dir: str = "data/images"
    mask_dir: str = "data/masks"
    prediction_dir: str = "outputs/predictions"
    report_dir: str = "outputs/reports"
    train_ratio: float = 0.8
    labels: dict[str, int] = field(default_factory=lambda: {"background": 0, "lesion": 1})

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "ExperimentConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)
