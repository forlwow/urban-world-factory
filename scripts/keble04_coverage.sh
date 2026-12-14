#!/usr/bin/env bash
# CPU only. No network, training, replay rerender or writes to existing artifacts.
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts/env_workspace.sh
set -u
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
run="$WM_DATA_ROOT/02_runs/keble04_3dgs_0006_surface_ab"
python -m wf.integrations.gsplat.audit_coverage --run-dir "$run" "$@"
