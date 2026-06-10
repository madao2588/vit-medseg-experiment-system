from __future__ import annotations

import importlib.util
import sys


REQUIRED_MODULES = [
    "numpy",
    "torch",
    "torchvision",
    "tqdm",
    "tensorboard",
    "tensorboardX",
    "ml_collections",
    "scipy",
    "h5py",
    "SimpleITK",
    "medpy",
]


def main() -> int:
    missing = [name for name in REQUIRED_MODULES if importlib.util.find_spec(name) is None]
    print(f"Python: {sys.version}")
    if missing:
        print("Missing modules:", ", ".join(missing))
        return 1
    print("Environment check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
