#!/usr/bin/env python3
"""Export local modifications in third_party/repos/<lib> as a tracked .patch file."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
REPOS_DIR = REPO_ROOT / "third_party" / "repos"
PATCHES_DIR = REPO_ROOT / "third_party" / "patches"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Snapshot git diff inside third_party/repos/<lib> into third_party/patches/<lib>/."
    )
    parser.add_argument("library", help="Library name under third_party/repos/")
    parser.add_argument("label", help="Short snake_case patch label, e.g. export_stair_mesh")
    args = parser.parse_args()

    repo_dir = REPOS_DIR / args.library
    if not (repo_dir / ".git").exists():
        raise SystemExit(f"Not a git checkout: {repo_dir}")

    diff = subprocess.check_output(["git", "diff"], cwd=repo_dir, text=True)
    if not diff.strip():
        raise SystemExit(f"No unstaged diff found in {repo_dir}. Nothing to snapshot.")

    out_dir = PATCHES_DIR / args.library
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(out_dir.glob("*.patch"))
    next_idx = len(existing) + 1
    patch_path = out_dir / f"{next_idx:03d}_{args.label}.patch"
    patch_path.write_text(diff, encoding="utf-8")
    print(f"Saved patch: {patch_path.relative_to(REPO_ROOT)} ({len(diff.splitlines())} lines)")


if __name__ == "__main__":
    main()
