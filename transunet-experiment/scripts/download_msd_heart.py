from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path


TASK02_HEART_URL = "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task02_Heart.tar"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download the MSD Task02 Heart archive used as a supplement dataset.")
    parser.add_argument(
        "--output",
        default="data/MSD_Heart/raw/Task02_Heart.tar",
        help="Output tar path.",
    )
    parser.add_argument("--check-only", action="store_true", help="Only print remote metadata without downloading.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite an existing archive.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    metadata = fetch_head(TASK02_HEART_URL)
    print(f"URL: {TASK02_HEART_URL}")
    print(f"Content-Length: {metadata.get('Content-Length', 'unknown')}")
    print(f"Last-Modified: {metadata.get('Last-Modified', 'unknown')}")
    print(f"ETag: {metadata.get('ETag', 'unknown')}")
    if args.check_only:
        return 0

    output = Path(args.output)
    if output.exists() and not args.overwrite:
        print(f"Archive already exists, use --overwrite to replace: {output}")
        return 0

    output.parent.mkdir(parents=True, exist_ok=True)
    sha256 = download(TASK02_HEART_URL, output)
    print(f"Wrote archive: {output}")
    print(f"SHA256: {sha256}")
    return 0


def fetch_head(url: str) -> dict[str, str]:
    request = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(request, timeout=30) as response:
        return dict(response.headers.items())


def download(url: str, output: Path) -> str:
    digest = hashlib.sha256()
    downloaded = 0
    next_report = 32 * 1024 * 1024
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
                next_report += 32 * 1024 * 1024
    return digest.hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
