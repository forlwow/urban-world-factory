"""Isolated GPU worker for 2DGS reconstruction (runs inside ``envs/gs2d``)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="2DGS reconstruction isolated worker")
    parser.add_argument("--request", type=Path, required=True)
    args = parser.parse_args()

    req = json.loads(args.request.read_text(encoding="utf-8"))
    raise NotImplementedError(
        f"GPU worker '{req['op_name']}' is scheduled for Week 3 on a single RTX 4090. "
        "Run scripts/setup_third_party.py gs2d and implement 2DGS -> SceneAsset export here."
    )


if __name__ == "__main__":
    main()
