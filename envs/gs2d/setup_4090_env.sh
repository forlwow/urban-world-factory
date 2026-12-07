#!/usr/bin/env bash
# Single-GPU RTX 4090 environment setup for 2DGS reconstruction & Z-buffer demo compositing.
# Usage:
#   bash envs/gs2d/setup_4090_env.sh
#   export WF_ENV_CMD_GS2D="conda run --no-capture-output -n gs2d python"
set -euo pipefail

ENV_NAME="${GS2D_CONDA_ENV:-gs2d}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

echo "[1/4] Fetching pinned 2DGS third-party repo..."
python3 "${REPO_ROOT}/scripts/setup_third_party.py" gs2d

echo "[2/4] Creating conda environment '${ENV_NAME}' (Python 3.10)..."
if ! conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  conda create -y -n "${ENV_NAME}" python=3.10
fi

echo "[3/4] Installing PyTorch 2.5.1 (CUDA 12.4, GCC 13 compatible) + 2DGS CUDA rasterizer extensions..."
conda run --no-capture-output -n "${ENV_NAME}" pip install --upgrade pip wheel setuptools
conda run --no-capture-output -n "${ENV_NAME}" pip install \
  torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
conda run --no-capture-output -n "${ENV_NAME}" pip install \
  ninja plyfile tqdm opencv-python-headless imageio imageio-ffmpeg mediapy open3d trimesh scipy matplotlib h5py pyyaml pydantic mujoco

GS2D_DIR="${REPO_ROOT}/third_party/repos/gs2d"
# GCC 13+ requires explicit #include <cstdint> for std::uintptr_t / uint32_t / uint64_t
RAST_HDR="${GS2D_DIR}/submodules/diff-surfel-rasterization/cuda_rasterizer/rasterizer_impl.h"
if [ -f "${RAST_HDR}" ] && ! grep -q "<cstdint>" "${RAST_HDR}"; then
  echo "[PATCH] Adding #include <cstdint> to ${RAST_HDR} (GCC 13+ fix)"
  sed -i '1i #include <cstdint>' "${RAST_HDR}"
fi

conda run --no-capture-output -n "${ENV_NAME}" pip install --no-build-isolation \
  "${GS2D_DIR}/submodules/diff-surfel-rasterization" \
  "${GS2D_DIR}/submodules/simple-knn"

echo "[4/4] Installing urban-world-factory package (editable)..."
conda run --no-capture-output -n "${ENV_NAME}" pip install --no-deps -e "${REPO_ROOT}"

echo ""
echo "[OK] 2DGS 4090 environment '${ENV_NAME}' is ready."
echo "Export before running wf:"
echo "  export WF_ENV_CMD_GS2D=\"conda run --no-capture-output -n ${ENV_NAME} python\""
