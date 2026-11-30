"""Isolated GPU worker for PGSR reconstruction (runs inside ``envs/pgsr``)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="PGSR reconstruction isolated worker")
    parser.add_argument("--request", type=Path, required=True)
    args = parser.parse_args()

    req = json.loads(args.request.read_text(encoding="utf-8"))
    raise NotImplementedError(
        f"GPU worker '{req['op_name']}' is ready for A/B reconstruction benchmarks on 4090."
    )


if __name__ == "__main__":
    main()
