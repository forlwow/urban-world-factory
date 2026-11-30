"""Isolated GPU worker for OmniRe / DriveStudio (runs inside ``envs/omnire``)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="OmniRe cross-layer isolated worker")
    parser.add_argument("--request", type=Path, required=True)
    args = parser.parse_args()

    req = json.loads(args.request.read_text(encoding="utf-8"))
    raise NotImplementedError(
        f"GPU worker '{req['op_name']}' wraps third_party/repos/drivestudio (50-100 frame clips "
        "for single RTX 4090 24GB). Run scripts/setup_third_party.py omnire first."
    )


if __name__ == "__main__":
    main()
