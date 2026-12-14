#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
source scripts/env_workspace.sh
set -u
mode=${1:-smoke}
gpu=${2:-0}
runs="$WM_DATA_ROOT/02_runs"
base="$runs/rl_0001"
turn="$runs/rl_0002"
train() {
    python scripts/s10_rl.py "$@" --gpu "$gpu" --envs "${ENVS:-2048}"
}
case "$mode" in
    smoke)
        ENVS=32
        out=$(mktemp -d -p "$runs" rl_smoke_XXXXXX)
        echo "$out"
        train base --out "$out/base" --iterations 2
        train turn --out "$out/turn" --iterations 2 --resume "$(cat "$out/base/checkpoint.txt")"
        ;;
    base|turn|all)
        if [[ $mode != turn ]]; then
            train base --out "$base" --iterations "${BASE_ITERS:-5000}"
        fi
        if [[ $mode != base ]]; then
            test -s "$base/checkpoint.txt" || { echo "Missing $base/checkpoint.txt"; exit 1; }
            train turn --out "$turn" --iterations "${TURN_ITERS:-3000}" --resume "$(cat "$base/checkpoint.txt")"
        fi
        ;;
    audit)
        python scripts/s10_turn_audit.py \
          --xml "${S10_MJCF_XML:-third_party/repos/deep_robotics_model/S10/mjcf/S10.xml}" \
          --policy "${S10_POLICY_ONNX:-third_party/repos/sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx}" \
          --policy "$base/export/policy.onnx" --policy "$turn/export/policy.onnx" \
          --out "$turn/turn_audit.json"
        ;;
    *) echo "usage: bash scripts/s10_rl.sh smoke|base|turn|all|audit [gpu]"; exit 2 ;;
esac
