"""Isolated GPU worker for offline batch Qwen2.5-VL-7B verification."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Qwen2.5-VL offline batch verifier worker")
    parser.add_argument("--request", type=Path, required=True)
    args = parser.parse_args()

    req = json.loads(args.request.read_text(encoding="utf-8"))
    raise NotImplementedError(
        f"GPU worker '{req['op_name']}' is scheduled for Week 7 on a single RTX 4090 (offline batch "
        "vLLM/Transformers Qwen2.5-VL-7B + wf.native.fvscore_compiler)."
    )


if __name__ == "__main__":
    main()
