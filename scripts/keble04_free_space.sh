#!/usr/bin/env bash
# Run from the world environment. Pass the physical GPU index as the first argument.
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts/env_workspace.sh
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
set -u
gpu="${1:-1}"
runs="$WM_DATA_ROOT/02_runs"
id=keble04_3dgs_0005_free_space_ab
common=(--gpu "$gpu" --free-space-ab --resume
        --capture-run "$runs/keble04_2dgs_0002_side_ab")
rollout="$runs/keble04_2dgs_0001_base"
test -s "$rollout/manifest.json" || { echo "Missing $rollout/manifest.json" >&2; exit 1; }
python -m wf.integrations.gsplat.run "${common[@]}" --smoke --run-id "${id}_smoke"
python -m wf.integrations.gsplat.run "${common[@]}" --rollout-run "$rollout" --run-id "$id"

# Only ship visual evidence and metrics. Keep large H5 files and checkpoints local.
(
  cd "$runs/$id/report"
  files=(ab_summary.json)
  for group in a b; do
    ep="demos/replay_$group/ep_00000"
    files+=("$ep"/{summary.json,frames.jsonl,sync_demo.mp4,sync_demo_textured.mp4,ground_audit_0009})
  done
  tar -cf "../${id}.tar" "${files[@]}"
)
echo "Upload $runs/$id/$id.tar"
