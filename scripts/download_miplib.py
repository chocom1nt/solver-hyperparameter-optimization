"""Download and safely extract the official MIPLIB 2017 Benchmark Set v2."""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARCHIVE_URL = "https://miplib.zib.de/downloads/benchmark.zip"
DEFAULT_MANIFEST_URL = "https://miplib.zib.de/downloads/benchmark-v2.test"
DEFAULT_MANIFEST = ROOT / "data/metadata/miplib2017_benchmark_v2.test"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(url: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "MILP-Solver-Tuner/1.0"},
    )
    try:
        with (
            urllib.request.urlopen(request, timeout=60) as response,
            partial.open("wb") as out,
        ):
            total = int(response.headers.get("Content-Length", "0") or 0)
            received = 0
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                received += len(chunk)
                if total:
                    print(f"\rDownloaded {received / total:.1%}", end="", flush=True)
        if total:
            print()
        os.replace(partial, destination)
        return destination
    except Exception:
        partial.unlink(missing_ok=True)
        raise


def read_manifest(path: Path) -> list[str]:
    names = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if len(names) != len(set(names)):
        raise ValueError("Manifest contains duplicate filenames")
    return names


def safe_extract_benchmark(
    archive_path: Path,
    manifest_path: Path,
    output_dir: Path,
) -> dict:
    expected = set(read_manifest(manifest_path))
    output_dir.mkdir(parents=True, exist_ok=True)
    extracted: list[str] = []
    missing: list[str] = []
    with zipfile.ZipFile(archive_path) as archive:
        bad_member = archive.testzip()
        if bad_member:
            raise RuntimeError(f"Corrupt ZIP member: {bad_member}")
        members_by_name = {}
        for info in archive.infolist():
            if info.is_dir():
                continue
            name = Path(info.filename).name
            if name in expected:
                members_by_name.setdefault(name, info)
        for name in sorted(expected):
            info = members_by_name.get(name)
            if info is None:
                missing.append(name)
                continue
            # Extract by streaming to an explicit destination, never extractall().
            destination = output_dir / name
            with archive.open(info) as source, destination.open("wb") as target:
                while True:
                    chunk = source.read(1024 * 1024)
                    if not chunk:
                        break
                    target.write(chunk)
            extracted.append(name)
    return {
        "manifest_count": len(expected),
        "extracted_count": len(extracted),
        "missing_in_archive": missing,
        "archive_sha256": sha256_file(archive_path),
        "extracted_directory": str(output_dir.resolve()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        default=ROOT / "data/downloads/benchmark.zip",
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/raw")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download the official benchmark.zip",
    )
    parser.add_argument(
        "--refresh-manifest",
        action="store_true",
        help="Download the official benchmark-v2.test",
    )
    args = parser.parse_args()

    try:
        if args.refresh_manifest:
            download_file(DEFAULT_MANIFEST_URL, args.manifest)
        if not args.manifest.exists():
            raise FileNotFoundError(f"Manifest not found: {args.manifest}")
        if args.download or not args.archive.exists():
            download_file(DEFAULT_ARCHIVE_URL, args.archive)
        if not args.archive.exists():
            raise FileNotFoundError(f"Benchmark archive not found: {args.archive}")
        report = safe_extract_benchmark(args.archive, args.manifest, args.data_dir)
        print(report)
        if report["missing_in_archive"]:
            raise SystemExit(2)
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
