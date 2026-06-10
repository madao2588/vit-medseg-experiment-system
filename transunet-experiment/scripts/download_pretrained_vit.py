from __future__ import annotations

import argparse
import hashlib
import sys
import time
import urllib.parse
import urllib.request
from urllib.error import URLError
from pathlib import Path


MODEL_NAME = "R50+ViT-B_16.npz"
DEFAULT_MODEL_URL = "https://storage.googleapis.com/vit_models/imagenet21k/R50%2BViT-B_16.npz"
DEFAULT_OUTPUT = f"model/vit_checkpoint/imagenet21k/{MODEL_NAME}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=f"Download the official ImageNet21k {MODEL_NAME} checkpoint for TransUNet."
    )
    parser.add_argument("--url", default=DEFAULT_MODEL_URL, help="Checkpoint URL.")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Output npz path.")
    parser.add_argument("--check-only", action="store_true", help="Only print remote metadata without downloading.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite an existing checkpoint.")
    parser.add_argument("--sha256", help="Expected SHA256. If provided, verify after download or for an existing file.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    url = normalize_model_url(args.url)
    metadata = fetch_head(url)
    print(f"Model: {MODEL_NAME}")
    print(f"URL: {url}")
    print(f"Content-Length: {metadata.get('Content-Length', 'unknown')}")
    print(f"Last-Modified: {metadata.get('Last-Modified', 'unknown')}")
    print(f"ETag: {metadata.get('ETag', 'unknown')}")
    if args.check_only:
        return 0

    output = Path(args.output)
    if output.exists() and not args.overwrite:
        print(f"Checkpoint already exists: {output}")
        actual = hash_file(output)
        print(f"SHA256: {actual}")
        return verify_sha256(actual, args.sha256)

    output.parent.mkdir(parents=True, exist_ok=True)
    actual = download(url, output)
    print(f"Wrote checkpoint: {output}")
    print(f"SHA256: {actual}")
    return verify_sha256(actual, args.sha256)


def normalize_model_url(url: str) -> str:
    parsed = urllib.parse.urlsplit(url)
    path = parsed.path.replace("+", "%2B")
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, path, parsed.query, parsed.fragment))


def fetch_head(url: str) -> dict[str, str]:
    request = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return dict(response.headers.items())
    except URLError as exc:
        print(f"HEAD request failed, continuing without remote metadata: {exc}", file=sys.stderr)
        return {}


def download(url: str, output: Path) -> str:
    last_error: Exception | None = None
    for attempt in range(1, 4):
        try:
            return _download_once(url, output)
        except URLError as exc:
            last_error = exc
            if output.exists():
                output.unlink()
            print(f"Download attempt {attempt} failed: {exc}", file=sys.stderr)
            time.sleep(2 * attempt)
    raise RuntimeError(f"Failed to download checkpoint after 3 attempts: {last_error}")


def _download_once(url: str, output: Path) -> str:
    digest = hashlib.sha256()
    downloaded = 0
    next_report = 64 * 1024 * 1024
    with urllib.request.urlopen(url, timeout=60) as response, output.open("wb") as handle:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            handle.write(chunk)
            digest.update(chunk)
            downloaded += len(chunk)
            if downloaded >= next_report:
                print(f"Downloaded {downloaded // (1024 * 1024)} MiB...")
                next_report += 64 * 1024 * 1024
    return digest.hexdigest()


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256(actual: str, expected: str | None) -> int:
    if not expected:
        return 0
    expected = expected.lower()
    if actual.lower() == expected:
        print("SHA256 verified.")
        return 0
    print(f"SHA256 mismatch. expected={expected} actual={actual}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
