"""Isolated GPU worker for NVIDIA Fixer (runs inside ``envs/nvidia_fixer``)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="NVIDIA Fixer isolated worker")
    parser.add_argument("--request", type=Path, required=True)
    args = parser.parse_args()

    req = json.loads(args.request.read_text(encoding="utf-8"))
    raise NotImplementedError(
        f"GPU worker '{req['op_name']}' is scheduled for Week 5 on a single RTX 4090 (~4.6GB VRAM). "
        "Run scripts/setup_third_party.py nvidia_fixer and hook Fixer inference here."
    )


if __name__ == "__main__":
    main()
