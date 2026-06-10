from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SourceFileRecord:
    path: str
    line_count: int
    size_bytes: int


@dataclass(frozen=True)
class MaterialCheckResult:
    json_path: Path
    markdown_path: Path
    source_manifest_path: Path


def build_source_manifest(source_root: str | Path) -> list[SourceFileRecord]:
    root = Path(source_root)
    if not root.exists():
        return []
    records: list[SourceFileRecord] = []
    for path in sorted(root.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        line_count = len(path.read_text(encoding="utf-8").splitlines())
        records.append(SourceFileRecord(relative, line_count, path.stat().st_size))
    return records


def build_material_check(
    *,
    source_root: str | Path,
    manual_path: str | Path,
    source_doc_path: str | Path,
    screenshot_dir: str | Path,
) -> dict[str, Any]:
    source_records = build_source_manifest(source_root)
    total_lines = sum(record.line_count for record in source_records)
    screenshots = _discover_screenshots(screenshot_dir)
    checks = [
        _check("source_files", bool(source_records), "已发现 Python 源程序文件", "未发现 Python 源程序文件"),
        _check("source_lines", total_lines >= 3000, "源程序行数达到 3000 行以上", "源程序行数不足 3000 行"),
        _check("manual_doc", Path(manual_path).exists(), "使用说明书文档存在", "缺少使用说明书文档"),
        _check("source_doc", Path(source_doc_path).exists(), "源程序 Word 文档存在", "缺少源程序 Word 文档"),
        _check("screenshots", bool(screenshots), "已发现说明书截图", "缺少说明书截图"),
    ]
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "ready" if all(item["passed"] for item in checks) else "needs_review",
        "source_summary": {
            "source_root": _display_path(Path(source_root)),
            "python_files": len(source_records),
            "total_lines": total_lines,
        },
        "materials": {
            "manual": _display_path(Path(manual_path)),
            "source_doc": _display_path(Path(source_doc_path)),
            "screenshot_dir": _display_path(Path(screenshot_dir)),
            "screenshots": screenshots,
        },
        "checks": checks,
    }


def write_material_check(
    *,
    output_dir: str | Path,
    source_root: str | Path,
    manual_path: str | Path,
    source_doc_path: str | Path,
    screenshot_dir: str | Path,
) -> MaterialCheckResult:
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    payload = build_material_check(
        source_root=source_root,
        manual_path=manual_path,
        source_doc_path=source_doc_path,
        screenshot_dir=screenshot_dir,
    )
    records = build_source_manifest(source_root)

    json_path = target / "material_check.json"
    markdown_path = target / "material_check.md"
    source_manifest_path = target / "source_manifest.csv"

    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    markdown_path.write_text(_render_markdown(payload), encoding="utf-8")
    _write_source_manifest(source_manifest_path, records)
    return MaterialCheckResult(json_path, markdown_path, source_manifest_path)


def _discover_screenshots(screenshot_dir: str | Path) -> list[str]:
    root = Path(screenshot_dir)
    if not root.exists():
        return []
    suffixes = {".png", ".jpg", ".jpeg"}
    return [path.name for path in sorted(root.iterdir()) if path.is_file() and path.suffix.lower() in suffixes]


def _display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        try:
            return str(Path("..") / path.resolve().relative_to(Path.cwd().resolve().parent))
        except ValueError:
            return path.name


def _check(code: str, passed: bool, ok_message: str, review_message: str) -> dict[str, str | bool]:
    return {
        "code": code,
        "passed": passed,
        "message": ok_message if passed else review_message,
    }


def _render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["source_summary"]
    lines = [
        "# 项目材料检查清单",
        "",
        f"- 状态：{payload['status']}",
        f"- Python 源文件数：{summary['python_files']}",
        f"- Python 源代码行数：{summary['total_lines']}",
        "",
        "## 检查结果",
        "",
        "| 项目 | 状态 | 说明 |",
        "| --- | --- | --- |",
    ]
    for item in payload["checks"]:
        status = "通过" if item["passed"] else "待补"
        lines.append(f"| {item['code']} | {status} | {item['message']} |")
    lines.extend(
        [
            "",
            "## 材料路径",
            "",
            f"- 使用说明书：`{payload['materials']['manual']}`",
            f"- 源程序文档：`{payload['materials']['source_doc']}`",
            f"- 截图目录：`{payload['materials']['screenshot_dir']}`",
            "",
        ]
    )
    return "\n".join(lines)


def _write_source_manifest(path: Path, records: list[SourceFileRecord]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "line_count", "size_bytes"])
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "path": record.path,
                    "line_count": str(record.line_count),
                    "size_bytes": str(record.size_bytes),
                }
            )
