#!/usr/bin/env python3
"""Clone pinned third-party libraries from third_party/manifest.yaml and apply patches."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = REPO_ROOT / "third_party" / "manifest.yaml"
REPOS_DIR = REPO_ROOT / "third_party" / "repos"
PATCHES_DIR = REPO_ROOT / "third_party" / "patches"


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"[cmd] {' '.join(cmd)}")
    subprocess.run(cmd, cwd=cwd, check=True)


def setup_library(name: str, cfg: dict) -> None:
    target = REPOS_DIR / name
    url = cfg["url"]
    ref = cfg.get("ref", "main")
    recursive = bool(cfg.get("recursive", False))

    if not target.exists():
        clone_cmd = ["git", "clone"]
        if recursive:
            clone_cmd.append("--recursive")
        clone_cmd.extend([url, str(target)])
        _run(clone_cmd)
    else:
        print(f"[skip clone] {target} already exists; fetching updates...")
        _run(["git", "fetch", "--all", "--tags"], cwd=target)

    _run(["git", "checkout", ref], cwd=target)

    patch_dir = PATCHES_DIR / name
    if patch_dir.exists():
        patches = sorted(patch_dir.glob("*.patch"))
        for patch in patches:
            check = subprocess.run(
                ["git", "apply", "--check", str(patch)],
                cwd=target,
                capture_output=True,
                text=True,
            )
            if check.returncode == 0:
                _run(["git", "apply", str(patch)], cwd=target)
                print(f"[applied patch] {patch.relative_to(REPO_ROOT)}")
            else:
                print(f"[skip patch] {patch.name} already applied or conflicted:\n{check.stderr}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch pinned third-party repos & apply patches.")
    parser.add_argument("libraries", nargs="*", help="Library names (empty = list available).")
    parser.add_argument("--all", action="store_true", help="Set up all libraries in manifest.yaml.")
    args = parser.parse_args()

    data = yaml.safe_load(MANIFEST_PATH.read_text(encoding="utf-8"))
    repos: dict = data.get("repositories", {})

    if args.all:
        selected = list(repos.keys())
    elif args.libraries:
        selected = args.libraries
    else:
        print("Available libraries in third_party/manifest.yaml:")
        for k, v in repos.items():
            print(f"  - {k:22s} ({v.get('tier', '')}) : {v.get('description', '')}")
        return

    for lib in selected:
        if lib not in repos:
            raise SystemExit(f"Unknown library '{lib}'. Check third_party/manifest.yaml.")
        setup_library(lib, repos[lib])


if __name__ == "__main__":
    main()
