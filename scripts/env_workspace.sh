#!/usr/bin/env bash
# Portable Layout-A workspace environment activator.
# Usage (from inside urban-world-factory/):
#   source scripts/env_workspace.sh
#
# Expected single-folder portable layout:
#   <workspace>/
#   ├── urban-world-factory/   (this Git repo)
#   └── data/                  (WM_DATA_ROOT: weights, datasets, runs, releases)

_WF_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
_WF_WORKSPACE_ROOT="$(cd "${_WF_REPO_ROOT}/.." && pwd)"

export WM_DATA_ROOT="${WM_DATA_ROOT:-${_WF_WORKSPACE_ROOT}/data}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"

# Auto-bind isolated conda environments if present on this machine
if command -v conda >/dev/null 2>&1; then
  _WF_CONDA_ENVS="$(conda env list | awk '{print $1}')"
  if echo "${_WF_CONDA_ENVS}" | grep -qx "gs2d"; then
    export WF_ENV_CMD_GS2D="${WF_ENV_CMD_GS2D:-conda run --no-capture-output -n gs2d python}"
  fi
  if echo "${_WF_CONDA_ENVS}" | grep -qx "gsplat"; then
    export WF_ENV_CMD_GSPLAT="${WF_ENV_CMD_GSPLAT:-conda run --no-capture-output -n gsplat python}"
  fi
  if echo "${_WF_CONDA_ENVS}" | grep -qx "isaac_s10"; then
    export WF_ENV_CMD_DEEPROBOTICS_S10="${WF_ENV_CMD_DEEPROBOTICS_S10:-conda run --no-capture-output -n isaac_s10 python}"
  fi
fi

export WF_ENV_CMD_DEEPROBOTICS_S10_MUJOCO="${WF_ENV_CMD_DEEPROBOTICS_S10_MUJOCO:-python3}"

mkdir -p "${WM_DATA_ROOT}"/{00_weights,01_artifacts,02_runs,03_releases}

echo "[urban-world-factory] Portable Workspace Ready (Layout A)"
echo "  Workspace    : ${_WF_WORKSPACE_ROOT}"
echo "  Repo         : ${_WF_REPO_ROOT}"
echo "  WM_DATA_ROOT : ${WM_DATA_ROOT}"
echo "  GS2D worker  : ${WF_ENV_CMD_GS2D:-<not installed yet; run bash envs/gs2d/setup_4090_env.sh>}"
echo "  MuJoCo worker: ${WF_ENV_CMD_DEEPROBOTICS_S10_MUJOCO}"
