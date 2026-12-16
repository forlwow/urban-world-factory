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
    control|control-check)
        args=()
        if [[ $mode == control-check ]]; then args+=(--dry-run); fi
        python scripts/s10_rl.py control --gpu "$gpu" --out "$runs/rl_0003" "${args[@]}"
        ;;
    audit|diagnose|compare|replay)
        official="${S10_POLICY_ONNX:-third_party/repos/sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx}"
        if [[ -z ${S10_POLICY_ONNX:-} && ! -f "$official" ]]; then
            official="../urban-world-factory/$official"
        fi
        out="$turn/turn_audit.json"
        args=()
        if [[ $mode != audit ]]; then
            report="$turn/report/turn_0002"
            if [[ $mode == compare ]]; then
                report="$runs/rl_0003/report/turn_0003"
                args+=(--policy "$runs/rl_0003/export/policy.onnx")
            fi
            report="${TURN_REPORT:-$report}"
            if [[ $mode == replay ]]; then
                python scripts/s10_turn_report.py "$report"
                exit
            fi
            out="$report/turn_audit.json"
            args+=(--traces)
        fi
        python scripts/s10_turn_audit.py \
          --xml "${S10_MJCF_XML:-third_party/repos/deep_robotics_model/S10/mjcf/S10.xml}" \
          --policy "$official" \
          --policy "$base/export/policy.onnx" --policy "$turn/export/policy.onnx" \
          --out "$out" "${args[@]}"
        if [[ $mode != audit ]]; then
            python scripts/s10_turn_report.py "$report"
        fi
        ;;
    *) echo "usage: bash scripts/s10_rl.sh smoke|base|turn|all|control-check|control|audit|diagnose|compare|replay [gpu]"; exit 2 ;;
esac
