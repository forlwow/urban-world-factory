#!/usr/bin/env bash
# Reuse the 0005 rollout, cached depth and local TLS on CPU.
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts/env_workspace.sh
set -u
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
run="$WM_DATA_ROOT/02_runs/keble04_3dgs_0005_free_space_ab"
for group in a b; do
    depth="$run/report/demos/replay_$group/ep_00000/background_depth.h5"
    test -s "$depth" || { echo "Missing cached replay: $depth" >&2; exit 1; }
done
python -m wf.integrations.gsplat.audit_depth --run-dir "$run"
