#!/usr/bin/env bash
# Reproducible single-RTX-4090 environment setup for `envs/deeprobotics_s10`
# Version targets for the x86_64 S10 trainer:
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
torch==2.7.0+cu128
torchvision==0.22.0+cu128
torchaudio==2.7.0+cu128
triton==3.3.0
tensordict==0.8.3
psutil==5.9.8
ipython==8.37.0
typing-extensions==4.12.2
setuptools==80.9.0
wheel==0.45.1
packaging==23.0
pytest==8.3.5
fastapi==0.115.7
starlette==0.45.3
numpy==1.26.0
ml-dtypes==0.5.1
onnx==1.19.1
onnxruntime==1.22.1
onnxscript==0.5.4
rsl-rl-lib==5.0.1
PINS
export PIP_CONSTRAINT="${PIP_CONSTRAINT:+$PIP_CONSTRAINT }$tmp/constraints.txt"

echo "=== [3/6] Restore Isaac Sim 5.1 and the CUDA 12.8 stack ==="
${RUN_IN_ENV} python -c 'import platform,sys
if platform.machine() != "x86_64" or sys.version_info[:2] != (3,11):
    raise SystemExit("Expected Linux x86_64 / Python 3.11 for this S10 environment")'
# Resolve all three together. Do not uninstall a working stack before fetching wheels.
${RUN_IN_ENV} python -m pip install numpy psutil ipython typing-extensions setuptools wheel packaging pytest toml
${RUN_IN_ENV} python -m pip install --index-url https://download.pytorch.org/whl/cu128 \
    torch torchvision torchaudio
# flatdict imports pkg_resources in setup.py. Use the local setuptools for this build.
${RUN_IN_ENV} python -m pip install --no-build-isolation 'flatdict==4.0.1'
check_torch() {
  ${RUN_IN_ENV} python -c 'import torch, torchvision, torchaudio
from importlib.metadata import version
for name, want in {"torch":"2.7.0+cu128","torchvision":"0.22.0+cu128","torchaudio":"2.7.0+cu128","triton":"3.3.0","psutil":"5.9.8","typing-extensions":"4.12.2","numpy":"1.26.0"}.items():
    if version(name) != want:
        raise SystemExit(f"{name}: expected {want}, found {version(name)}")
print("Torch",torch.__version__,"CUDA runtime",torch.version.cuda)'
}
check_torch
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
# Sim 5.1 kernel pins FastAPI 0.115.7 (<0.46 Starlette), but Lab v2.3.2
# pins Starlette 0.49.1. Keep the upstream checkout intact. The editable
# install must reference a persistent copy, not the temporary staging area.
prefix=$(${RUN_IN_ENV} python -c 'import sys; print(sys.prefix)')
[[ "$prefix" == /* && -d "$prefix" ]] || { echo "Invalid Conda prefix: $prefix"; exit 1; }
compat="$prefix/share/wf-isaaclab-2.3.2-sim51-v1"
if [[ ! -e "$compat" ]]; then
  mkdir -p "$prefix/share" "$tmp/compat"
  if [[ -e "$ISAACLAB_DIR/.git" ]]; then
    git -C "$ISAACLAB_DIR" archive "$tag" | tar -x -C "$tmp/compat"
  else
    cp -a "$ISAACLAB_DIR/." "$tmp/compat/"
  fi
  spec="$tmp/compat/source/isaaclab/setup.py"
  grep -Fq '"starlette==0.49.1"' "$spec" || { echo "Unexpected Isaac Lab dependency declaration"; exit 1; }
  sed -i 's/"starlette==0\.49\.1"/"starlette==0.45.3"/' "$spec"
  mv -T "$tmp/compat" "$compat"
fi
grep -Fq '"starlette==0.45.3"' "$compat/source/isaaclab/setup.py"
echo "Using Isaac Lab training copy: $compat"
# Install the six local Lab packages in one transaction using the build tools
# above. Avoid six fresh build environments and skip the IDE setup. Keep
# dependency resolution enabled. RSL-RL is installed separately for S10.
lab_args=()
for module in isaaclab isaaclab_assets isaaclab_tasks isaaclab_rl isaaclab_mimic isaaclab_contrib; do
  test -f "$compat/source/$module/setup.py" || { echo "Missing Isaac Lab module: $module"; exit 1; }
  lab_args+=(-e "$compat/source/$module")
done
${RUN_IN_ENV} python -m pip install --no-build-isolation "${lab_args[@]}"
${RUN_IN_ENV} python -c 'from importlib.metadata import version
for pkg in ("packaging", "pytest", "fastapi", "starlette", "flatdict", "isaaclab", "isaaclab_tasks", "isaaclab_rl"):
    print(pkg, version(pkg))'
${RUN_IN_ENV} python -m pip install tensordict rsl-rl-lib onnxscript
check_torch
${RUN_IN_ENV} python -m pip check

echo "=== [5/6] Pulling pinned DeepRoboticsLab repos & installing packages ==="
for dep in deep_robotics_model rl_training sdk_deploy; do
  dir="$REPO_ROOT/third_party/repos/$dep"
  if [[ -d "$dir" && ! -e "$dir/.git" ]]; then
    rmdir -- "$dir" || { echo "Preserving incomplete checkout at $dir. Inspect before retrying."; exit 1; }
  fi
done
${RUN_IN_ENV} python -m pip install pyyaml
${RUN_IN_ENV} python "${REPO_ROOT}/scripts/setup_third_party.py" deep_robotics_model rl_training sdk_deploy
git -C "${REPO_ROOT}/third_party/repos/rl_training" submodule update --init --recursive
${RUN_IN_ENV} python -m pip install --no-build-isolation -e "${REPO_ROOT}/third_party/repos/rl_training/source/rl_training"
${RUN_IN_ENV} python -m pip install --no-build-isolation -e "${REPO_ROOT}"

echo "=== [6/6] Fixing Conda C++ runtime (CXXABI_1.3.15) & verifying S10 task ==="
conda install -y -n "${ENV_NAME}" -c conda-forge "libstdcxx-ng>=15" || true
CONDA_PREFIX="$(conda info --base)/envs/${ENV_NAME}" \
  ${RUN_IN_ENV} python "${REPO_ROOT}/third_party/repos/rl_training/scripts/tools/setup_conda_runtime.py" || true

check_torch
${RUN_IN_ENV} python -c 'import numpy, numba, onnx, onnxruntime, torch, tensordict, rsl_rl
from importlib.metadata import version
assert version("tensordict") == "0.8.3" and version("rsl-rl-lib") == "5.0.1"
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
