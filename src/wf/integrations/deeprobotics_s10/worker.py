"""Isolated worker executed inside ``envs/deeprobotics_s10`` (Isaac Sim 5.1.0 + Isaac Lab 2.3.2).

Run only as a subprocess spawned by ``wf.integrations.deeprobotics_s10.op``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="DEEP Robotics Lynx S10 isolated worker")
    parser.add_argument("--request", type=Path, required=True)
    args = parser.parse_args()

    req = json.loads(args.request.read_text(encoding="utf-8"))
    op_name = req["op_name"]
    raise NotImplementedError(
        f"GPU worker '{op_name}' is ready for Week 2 implementation on a 4090 node. "
        "Install envs/deeprobotics_s10 (Isaac Sim 5.1.0 + Isaac Lab 2.3.2 + "
        "third_party/repos/rl_training) and bind ext/s10_campus_cfg.py here."
    )


if __name__ == "__main__":
    main()
