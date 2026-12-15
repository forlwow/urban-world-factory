#!/usr/bin/env bash
# 0013 only. Existing 0007 checkpoints and S10 telemetry are read-only.
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts/env_workspace.sh
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
set -u
gpu="${1:-1}"
mode="${2:-audit}"
run="$WM_DATA_ROOT/02_runs/keble04_3dgs_0007_ground_ab"
if [[ ! "$gpu" =~ ^[0-9]+$ || $# -gt 4 ]]; then
  echo "Usage: $0 [gpu] [smoke|audit|full] [mask for full] [a|b|ab]" >&2
  exit 2
fi
if [[ ! -s "$run/manifest.json" ]]; then
  echo "Missing $run/manifest.json. Use the original 0007 server data." >&2
  exit 1
fi
args=(--run-dir "$run" --mode "$mode" --group "${4:-ab}")
if [[ -n "${3:-}" ]]; then args+=(--mask "$3"); fi
export CUDA_VISIBLE_DEVICES="$gpu" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
# Preserve quotes in a custom worker command without shell evaluation.
python - "${WF_ENV_CMD_GSPLAT:-python}" "${args[@]}" <<'PY'
import os
import shlex
import sys
cmd = shlex.split(sys.argv[1])
os.execvp(cmd[0], [*cmd, "-m", "wf.integrations.gsplat.audit_contribution", *sys.argv[2:]])
PY
