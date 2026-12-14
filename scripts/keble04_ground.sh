#!/usr/bin/env bash
# 0007 only. Run in world with gsplat available as a separate worker.
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts/env_workspace.sh
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
set -u
gpu="${1:-1}"
mode="${2:-all}"
[[ "$mode" == all || "$mode" == smoke ]] || { echo "Usage: $0 [gpu] [smoke|all]" >&2; exit 2; }
runs="$WM_DATA_ROOT/02_runs"
id=keble04_3dgs_0007_ground_ab
run="$runs/$id"
capture="$runs/keble04_2dgs_0002_side_ab"
rollout="$runs/keble04_2dgs_0001_base"
for dir in "$capture" "$rollout"; do
  test -s "$dir/manifest.json" || { echo "Missing $dir/manifest.json" >&2; exit 1; }
done
common=(--gpu "$gpu" --ground-ab --resume --capture-run "$capture")
python -m wf.integrations.gsplat.run "${common[@]}" --smoke --run-id "${id}_smoke"
python - "${run}_smoke/report/ab_summary.json" <<'PY'
import json, sys
with open(sys.argv[1]) as stream:
    report = json.load(stream)
for key in ("a", "b"):
    r = report[key]
    if not (r["free_space_steps"] and r["final_depth_weight"] >= 0.005
            and r["surface_rays"] and r["ground_seed_count"] >= 100 and bool(r["ground_matches"]) == (key == "b")):
        raise SystemExit(f"Unexpected 0007 smoke supervision: {key}")
    print(key, "ground seeds/matches", r["ground_seed_count"], r["ground_matches"])
    print(key, "seconds", r["elapsed_seconds"], "peak MiB", r["training_peak_reserved_bytes"]//2**20,
          "surface steps/rays", r["surface_steps"], r["surface_rays"])
PY
if [[ "$mode" == smoke ]]; then exit 0; fi
python -m wf.integrations.gsplat.run "${common[@]}" --rollout-run "$rollout" --run-id "$id"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
baseline="$runs/keble04_3dgs_0006_surface_ab"
opts=()
if test -s "$baseline/report/demos/replay_b/ep_00000/background_depth.h5"; then
  opts+=(--baseline-b "$baseline")
else
  echo "0006-B depth unavailable. Running 0007 A/B only." >&2
fi
python -m wf.integrations.gsplat.audit_depth --run-dir "$run" "${opts[@]}"
(
  cd "$run/report"
  files=(ab_summary.json)
  for group in a b; do
    ep="demos/replay_$group/ep_00000"
    files+=("$ep"/{summary.json,frames.jsonl,sync_demo.mp4,sync_demo_textured.mp4,ground_audit_0009,surface_0011/frames.jsonl})
  done
  tar -cf "../$id.tar" "${files[@]}" -C .. "${id}_depth_0010.tar"
)
python -m wf.integrations.gsplat.audit_coverage --run-dir "$run"
echo "Upload $run/$id.tar"
