#!/usr/bin/env bash
# Lightweight pure-CPU/EGL environment setup for `envs/deeprobotics_s10_mujoco`
# Runs official S10 MJCF (S10.xml / S10_track.xml) + official policy.onnx without a GPU.
#
# Usage:
#   bash envs/deeprobotics_s10_mujoco/setup_mujoco_env.sh [VENV_DIR=.venv_s10_mujoco]
set -euo pipefail

VENV_DIR="${1:-.venv_s10_mujoco}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

if command -v uv >/dev/null 2>&1; then
  uv venv "${VENV_DIR}"
  uv pip install --python "${VENV_DIR}/bin/python" -e "${REPO_ROOT}" \
    mujoco onnxruntime imageio imageio-ffmpeg matplotlib pillow
else
  python3 -m venv "${VENV_DIR}"
  "${VENV_DIR}/bin/pip" install --upgrade pip
  "${VENV_DIR}/bin/pip" install -e "${REPO_ROOT}" \
    mujoco onnxruntime imageio imageio-ffmpeg matplotlib pillow
fi

"${VENV_DIR}/bin/python" "${REPO_ROOT}/scripts/setup_third_party.py" deep_robotics_model sdk_deploy

cat <<EOF

========================================================================
DONE! Export before running CPU MuJoCo S10 rollouts:

  export WF_ENV_CMD_DEEPROBOTICS_S10_MUJOCO="$(cd "${VENV_DIR}" && pwd)/bin/python"
  export WM_DATA_ROOT=/tmp/wm_data
  wf run recipes/w2_s10_mujoco_cpu.yaml --resume
========================================================================
EOF
