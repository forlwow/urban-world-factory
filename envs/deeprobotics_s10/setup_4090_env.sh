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

# Pin the simulator ABI throughout this process, including Isaac Lab's pip calls.
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
cat > "$tmp/constraints.txt" <<'PINS'
numpy==1.26.0
ml-dtypes==0.5.1
onnx==1.19.1
onnxruntime==1.22.1
onnxscript==0.5.4
rsl-rl-lib==5.0.1
PINS
export PIP_CONSTRAINT="${PIP_CONSTRAINT:+$PIP_CONSTRAINT }$tmp/constraints.txt"

echo "=== [3/6] Checking Isaac Sim and repairing the ONNX stack ==="
if ! ${RUN_IN_ENV} python -c 'from importlib.metadata import version; assert all(version(p) in ("5.1.0", "5.1.0.0") for p in ("isaacsim","isaacsim-kernel"))'; then
  ${RUN_IN_ENV} python -m pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com
fi
${RUN_IN_ENV} python -m pip install numpy ml-dtypes onnx onnxruntime imageio imageio-ffmpeg matplotlib pillow

echo "=== [4/6] Installing Isaac Lab v2.3.2 ==="
tag=v2.3.2
if [[ ! -f "$ISAACLAB_DIR/isaaclab.sh" ]]; then
  if [[ -e "$ISAACLAB_DIR" ]]; then
    # Only remove an empty directory. Preserve incomplete downloads or local changes.
    rmdir -- "$ISAACLAB_DIR" || { echo "Incomplete directory preserved. Pass a fresh IsaacLab path as argument 2."; exit 1; }
  fi
  mkdir -p "$(dirname "$ISAACLAB_DIR")"
  for attempt in 1 2 3; do
    if git -c http.version=HTTP/1.1 clone --branch "$tag" --depth 1 --single-branch \
      https://github.com/isaac-sim/IsaacLab.git "$tmp/lab-$attempt"; then
      mv -T "$tmp/lab-$attempt" "$ISAACLAB_DIR"
      break
    fi
    sleep "$attempt"
  done
  if [[ ! -f "$ISAACLAB_DIR/isaaclab.sh" ]]; then
    echo "Git clone failed. Trying the official tag archive."
    curl --fail --location --proto '=https' --retry 3 --retry-all-errors \
      "https://codeload.github.com/isaac-sim/IsaacLab/tar.gz/refs/tags/$tag" -o "$tmp/lab.tgz"
    tar -xzf "$tmp/lab.tgz" -C "$tmp"
    test -f "$tmp/IsaacLab-2.3.2/isaaclab.sh"
    echo "$tag" > "$tmp/IsaacLab-2.3.2/.wf-release"
    mv -T "$tmp/IsaacLab-2.3.2" "$ISAACLAB_DIR"
  fi
fi
if [[ -e "$ISAACLAB_DIR/.git" ]]; then
  git -C "$ISAACLAB_DIR" describe --tags --exact-match HEAD | grep -Fxq "$tag" || {
    echo "Expected Isaac Lab $tag. Use a separate path for this version."; exit 1;
  }
elif ! grep -Fxq "$tag" "$ISAACLAB_DIR/.wf-release"; then
  echo "Unknown Isaac Lab version. Use a fresh directory or a $tag checkout."; exit 1
fi
# Isaac Lab's rsl_rl extra requests 3.1.2. The pinned S10 trainer needs 5.0.1.
(cd "$ISAACLAB_DIR" && ${RUN_IN_ENV} bash ./isaaclab.sh --install none)
${RUN_IN_ENV} python -m pip install rsl-rl-lib onnxscript

echo "=== [5/6] Pulling pinned DeepRoboticsLab repos & installing packages ==="
${RUN_IN_ENV} python -m pip install pyyaml
${RUN_IN_ENV} python "${REPO_ROOT}/scripts/setup_third_party.py" deep_robotics_model rl_training sdk_deploy
git -C "${REPO_ROOT}/third_party/repos/rl_training" submodule update --init --recursive
${RUN_IN_ENV} python -m pip install -e "${REPO_ROOT}/third_party/repos/rl_training/source/rl_training"
${RUN_IN_ENV} python -m pip install -e "${REPO_ROOT}"

echo "=== [6/6] Fixing Conda C++ runtime (CXXABI_1.3.15) & verifying S10 task ==="
conda install -y -n "${ENV_NAME}" -c conda-forge "libstdcxx-ng>=15" || true
CONDA_PREFIX="$(conda info --base)/envs/${ENV_NAME}" \
  ${RUN_IN_ENV} python "${REPO_ROOT}/third_party/repos/rl_training/scripts/tools/setup_conda_runtime.py" || true

${RUN_IN_ENV} python -c 'import numpy, numba, onnx, onnxruntime, torch
from importlib.metadata import version
assert numpy.__version__ == "1.26.0" and version("rsl-rl-lib") == "5.0.1"
print("NumPy", numpy.__version__, "ONNX", onnx.__version__, "ORT", onnxruntime.__version__, "CUDA", torch.cuda.is_available())'
${RUN_IN_ENV} python -m pip check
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
