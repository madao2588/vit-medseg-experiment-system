from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from typing import Any


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Check local CUDA and PyTorch CUDA readiness.")
    parser.add_argument("--json", action="store_true", help="Print a JSON report.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    report = check_cuda_status()
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(f"status: {report['status']}")
        print(f"cuda_ready: {report['cuda_ready']}")
        print(f"torch_version: {report['torch'].get('version')}")
        print(f"torch_cuda_version: {report['torch'].get('cuda_version')}")
        print(f"nvidia_smi_available: {report['nvidia_smi'].get('available')}")
        for note in report["notes"]:
            print(f"- {note}")
    return 0


def check_cuda_status() -> dict[str, Any]:
    torch_info = inspect_torch()
    nvidia_smi = inspect_nvidia_smi()
    cuda_ready = bool(torch_info.get("cuda_available"))
    notes = []

    if not nvidia_smi["available"]:
        notes.append("nvidia-smi was not found. Install/repair the NVIDIA driver before CUDA inference or training.")
    if torch_info.get("import_error"):
        notes.append("PyTorch is not importable in this Python environment.")
    elif not torch_info.get("cuda_available"):
        notes.append("PyTorch imported, but torch.cuda.is_available() is false. Install a CUDA-enabled PyTorch wheel when GPU is available.")
    else:
        notes.append("CUDA is available to PyTorch.")

    return {
        "status": "ok",
        "cuda_ready": cuda_ready,
        "torch": torch_info,
        "nvidia_smi": nvidia_smi,
        "recommended_install": {
            "stable_cuda": "CUDA 12.6 PyTorch wheel",
            "command": "python -m pip install --upgrade --force-reinstall torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126",
            "note": "The force reinstall flag is included to replace an existing CPU-only torch wheel in this venv.",
        },
        "notes": notes,
    }


def inspect_torch() -> dict[str, Any]:
    try:
        import torch
    except Exception as exc:  # pragma: no cover - depends on local environment
        return {"import_error": repr(exc)}

    info: dict[str, Any] = {
        "version": getattr(torch, "__version__", None),
        "cuda_version": getattr(torch.version, "cuda", None),
        "cuda_available": bool(torch.cuda.is_available()),
        "device_count": int(torch.cuda.device_count()),
    }
    if info["cuda_available"]:
        devices = []
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            devices.append(
                {
                    "index": index,
                    "name": torch.cuda.get_device_name(index),
                    "capability": list(torch.cuda.get_device_capability(index)),
                    "total_memory_gb": round(props.total_memory / (1024**3), 3),
                }
            )
        info["devices"] = devices
    return info


def inspect_nvidia_smi() -> dict[str, Any]:
    executable = shutil.which("nvidia-smi")
    if not executable:
        return {"available": False}
    try:
        completed = subprocess.run(
            [executable, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=10,
        )
    except Exception as exc:  # pragma: no cover - depends on local driver
        return {"available": True, "error": repr(exc)}

    return {
        "available": True,
        "returncode": completed.returncode,
        "stdout": completed.stdout.strip(),
        "stderr": completed.stderr.strip(),
    }


if __name__ == "__main__":
    raise SystemExit(main())
