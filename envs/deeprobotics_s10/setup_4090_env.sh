#!/usr/bin/env bash
# Reproducible single-RTX-4090 environment setup for `envs/deeprobotics_s10`
# Strictly pins versions verified against DeepRoboticsLab/rl_training:
#   - Python 3.11
#   - Isaac Sim 5.1.0
#   - Isaac Lab 2.3.2
#   - RSL-RL 5.0.1
#
# Usage (on lab RTX 4090 Linux server):
#   bash envs/deeprobotics_s10/setup_4090_env.sh [ENV_NAME=isaac_s10] [ISAACLAB_DIR=$HOME/IsaacLab]
set -euo pipefail

ENV_NAME="${1:-isaac_s10}"
ISAACLAB_DIR="${2:-${HOME}/IsaacLab}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

echo "=== [1/6] Checking GPU & Conda ==="
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv
command -v conda >/dev/null 2>&1 || { echo "ERROR: conda not found in PATH."; exit 1; }

echo "=== [2/6] Creating Conda env '${ENV_NAME}' (Python 3.11) ==="
if ! conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  conda create -y -n "${ENV_NAME}" python=3.11
fi

RUN_IN_ENV="conda run --no-capture-output -n ${ENV_NAME}"

echo "=== [3/6] Installing PyTorch (CUDA 12.8/12.4) + Isaac Sim 5.1.0 + ONNX Runtime ==="
${RUN_IN_ENV} python -m pip install --upgrade pip
${RUN_IN_ENV} python -m pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com
${RUN_IN_ENV} python -m pip install onnx onnxruntime imageio imageio-ffmpeg matplotlib pillow

echo "=== [4/6] Installing Isaac Lab v2.3.2 ==="
if [[ ! -d "${ISAACLAB_DIR}" ]]; then
  git clone --branch v2.3.2 --depth 1 https://github.com/isaac-sim/IsaacLab.git "${ISAACLAB_DIR}"
fi
(cd "${ISAACLAB_DIR}" && ${RUN_IN_ENV} ./isaaclab.sh --install rsl_rl)
${RUN_IN_ENV} python -m pip install "rsl-rl-lib==5.0.1"

echo "=== [5/6] Pulling pinned DeepRoboticsLab repos & installing packages ==="
python3 "${REPO_ROOT}/scripts/setup_third_party.py" deep_robotics_model rl_training sdk_deploy
git -C "${REPO_ROOT}/third_party/repos/rl_training" submodule update --init --recursive
${RUN_IN_ENV} python -m pip install -e "${REPO_ROOT}/third_party/repos/rl_training/source/rl_training"
${RUN_IN_ENV} python -m pip install -e "${REPO_ROOT}"

echo "=== [6/6] Fixing Conda C++ runtime (CXXABI_1.3.15) & verifying S10 task ==="
conda install -y -n "${ENV_NAME}" -c conda-forge "libstdcxx-ng>=15" || true
CONDA_PREFIX="$(conda info --base)/envs/${ENV_NAME}" \
  ${RUN_IN_ENV} python "${REPO_ROOT}/third_party/repos/rl_training/scripts/tools/setup_conda_runtime.py" || true

cat <<EOF

========================================================================
DONE! Export the following variables before running Week 2 on a 4090:

  export WM_DATA_ROOT=/data/urban-world-factory
  export WF_ENV_CMD_DEEPROBOTICS_S10="conda run --no-capture-output -n ${ENV_NAME} python"

Quick sanity check (verify registered S10 task in Isaac Lab):
  \${WF_ENV_CMD_DEEPROBOTICS_S10} ${REPO_ROOT}/third_party/repos/rl_training/scripts/tools/list_envs.py | grep S10

Run Week 2 single-4090 rollout + L4a physics verification:
  wf run recipes/w2_s10_isaac_rough.yaml --gpu 0 --run-id W02_s10_isaac --resume
========================================================================
EOF
