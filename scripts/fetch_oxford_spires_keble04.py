#!/usr/bin/env python3
"""Download Oxford Spires Keble College 04 source files (~2.7 GB) into $WM_DATA_ROOT.

Downloads the official artifacts from ``ori-drs/oxford_spires_dataset`` on
Hugging Face:
  1. ``novel_view_synthesis_benchmark/training_data/nvs_keble_04.zip``
  2. ``reconstruction_benchmark/2024-03-12-keble-college-04/gt_cloud_merged.pcd``
  3. ``sequences/2024-03-12-keble-college-04/processed/trajectory/gt-tum.txt`` (centimetre-accurate TLS-frame GT trajectory for Sim(3) metric alignment)

With --mobile-lidar, fetches the image-synchronized mobile PCDs and reference
range PNGs. The preparation stage reads mobile PCDs directly from the ZIP.

Supports HTTP Range resume and ``HF_ENDPOINT`` mirror override (e.g.,
``export HF_ENDPOINT=https://hf-mirror.com``).
"""

from __future__ import annotations

import argparse
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

HF_DATASET_REPO = "ori-drs/oxford_spires_dataset"
DEFAULT_FILES: dict[str, str] = {
    "nvs_keble_04.zip": "novel_view_synthesis_benchmark/training_data/nvs_keble_04.zip",
    "gt_cloud_merged.pcd": "reconstruction_benchmark/2024-03-12-keble-college-04/gt_cloud_merged.pcd",
    "gt-tum.txt": "sequences/2024-03-12-keble-college-04/processed/trajectory/gt-tum.txt",
}

MOBILE_LIDAR_REVISION = "3ec40ae603cdabd68ddb9f2c574550791cbb561a"
MOBILE_LIDAR_PREFIX = "sequences/2024-03-12-keble-college-04/processed"
MOBILE_LIDAR_FILES = {
    "undist-clouds-image-synced.zip": "lidar-undistortion/undist-clouds-image-synced.zip",
    "depths_euc.zip": "lidar-depths/depths_euc.zip",
}


def build_hf_resolve_url(rel_path: str, hf_endpoint: str | None = None, revision: str = "main") -> str:
    """Build the direct Hugging Face resolve URL for a dataset file."""
    base = (hf_endpoint or os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")
    return f"{base}/datasets/{HF_DATASET_REPO}/resolve/{revision}/{rel_path.lstrip('/')}"


class _Redirect308Handler(urllib.request.HTTPRedirectHandler):
    """Python 3.10 urllib does not auto-follow HTTP 308 Permanent Redirect (used by HF Xet/mirrors)."""

    http_error_308 = urllib.request.HTTPRedirectHandler.http_error_302


def download_with_resume(url: str, dest: Path, chunk_bytes: int = 4 * 1024 * 1024) -> Path:
    """Download ``url`` to ``dest`` using ``.part`` staging, following 308 redirects & Range resume."""
    import shutil
    import subprocess

    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[SKIP] Already exists: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
        return dest

    part = dest.with_suffix(dest.suffix + ".part")
    curl_bin = shutil.which("curl")
    if curl_bin:
        print(f"[GET via curl] {url}")
        cmd = [curl_bin, "-fL", "-C", "-", "--retry", "5", "--retry-delay", "3", "-o", str(part), url]
        subprocess.run(cmd, check=True)
        part.replace(dest)
        print(f"[DONE] Saved {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
        return dest

    existing = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": "urban-world-factory/0.1"}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"
        print(f"[RESUME] {dest.name} from {existing / 1e6:.1f} MB")
    else:
        print(f"[GET] {url}")

    opener = urllib.request.build_opener(_Redirect308Handler)
    req = urllib.request.Request(url, headers=headers)
    with opener.open(req, timeout=60) as resp:
        status = getattr(resp, "status", 200)
        mode = "ab" if (existing > 0 and status == 206) else "wb"
        if mode == "wb":
            existing = 0
        total_hdr = resp.headers.get("Content-Length")
        total = (existing + int(total_hdr)) if total_hdr and total_hdr.isdigit() else None
        downloaded = existing
        last_pct = -1
        with part.open(mode) as fh:
            while True:
                buf = resp.read(chunk_bytes)
                if not buf:
                    break
                fh.write(buf)
                downloaded += len(buf)
                if total:
                    pct = int(100 * downloaded / total)
                    if pct >= last_pct + 5 or pct == 100:
                        print(f"  {dest.name}: {pct:3d}% ({downloaded / 1e6:.1f} / {total / 1e6:.1f} MB)")
                        last_pct = pct
                else:
                    print(f"  {dest.name}: {downloaded / 1e6:.1f} MB")

    part.replace(dest)
    print(f"[DONE] Saved {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest


def extract_zip(zip_path: Path, out_dir: Path) -> Path:
    """Extract ``nvs_keble_04.zip`` safely into ``out_dir`` if not already extracted."""
    marker = out_dir / ".extracted_ok"
    if marker.exists():
        print(f"[SKIP] Already extracted: {out_dir}")
        return out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[UNZIP] {zip_path.name} -> {out_dir}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)
    marker.write_text(f"extracted from {zip_path.name}\n", encoding="utf-8")
    print(f"[DONE] Extracted {zip_path.name}")
    return out_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fetch Oxford Spires Keble College 04 (nvs_keble_04.zip + gt_cloud_merged.pcd)."
    )
    repo_root = Path(__file__).resolve().parents[1]
    env_root = os.environ.get("WM_DATA_ROOT")
    default_root = Path(env_root).expanduser().resolve() if env_root else (repo_root.parent / "data").resolve()
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=default_root / "01_artifacts" / "raw_captures" / "oxford_spires_keble_04_source",
        help="Destination directory outside Git (default: $WM_DATA_ROOT or sibling ../data).",
    )
    parser.add_argument(
        "--hf-endpoint",
        type=str,
        default=None,
        help="Optional Hugging Face mirror base URL (default: $HF_ENDPOINT or https://huggingface.co).",
    )
    parser.add_argument(
        "--mobile-lidar", action="store_true",
        help="Also download the two mobile LiDAR archives into mobile_lidar/ (about 7.3 GB).",
    )
    parser.add_argument(
        "--no-extract",
        action="store_true",
        help="Only download archives without unzipping nvs_keble_04.zip.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved URLs and target paths without downloading.",
    )
    args = parser.parse_args(argv)

    out_dir = args.out_dir.resolve()
    for local_name, rel_path in DEFAULT_FILES.items():
        url = build_hf_resolve_url(rel_path, hf_endpoint=args.hf_endpoint)
        dest = out_dir / local_name
        if args.dry_run:
            print(f"[DRY-RUN] {url} -> {dest}")
            continue
        download_with_resume(url, dest)

    if args.mobile_lidar:
        for local_name, path in MOBILE_LIDAR_FILES.items():
            url = build_hf_resolve_url(
                f"{MOBILE_LIDAR_PREFIX}/{path}", hf_endpoint=args.hf_endpoint,
                revision=MOBILE_LIDAR_REVISION,
            )
            mobile_dir = out_dir / "mobile_lidar"
            dest = mobile_dir / local_name
            existing_hf_path = mobile_dir / MOBILE_LIDAR_PREFIX / path
            if existing_hf_path.is_file() and not dest.is_file():
                dest = existing_hf_path
            if args.dry_run:
                print(f"[DRY-RUN] {url} -> {dest}")
            else:
                download_with_resume(url, dest)

    if not args.dry_run and not args.no_extract:
        extract_zip(out_dir / "nvs_keble_04.zip", out_dir / "nvs_keble_04")

    if args.mobile_lidar and not args.dry_run:
        print("3DGS workflow: docs/rendering/KEBLE04_GSPLAT_LIDAR.md")
    elif not args.dry_run:
        print("\nNext step (CPU ingest + TLS terrain prep):")
        print(f"  export OXFORD_KEBLE04_DIR={out_dir}")
        print("  wf run recipes/w3_oxford_keble_cpu_sim.yaml --run-id W03_keble04_tls_cpu")
        print("Or full 4090 GPU 2DGS + depth-composited Demo:")
        print("  wf run recipes/w3_oxford_keble_demo.yaml --gpu 0 --run-id W03_keble04_demo --resume")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
