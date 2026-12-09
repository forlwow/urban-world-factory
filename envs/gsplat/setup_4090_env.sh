#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if ! conda run -n gsplat python -c 'import sys; assert sys.version_info[:2] == (3, 10)' >/dev/null 2>&1; then
  if conda run -n gsplat python --version >/dev/null 2>&1; then
    echo "The gsplat environment exists with a different Python version. Use Python 3.10 for this wheel." >&2
    exit 1
  fi
  conda create -y -n gsplat python=3.10 pip
fi

gsplat_python() { conda run --no-capture-output -n gsplat python "$@"; }
gsplat_python -m pip install torch==2.4.0+cu124 torchvision==0.19.0+cu124 \
  --index-url https://download.pytorch.org/whl/cu124
gsplat_python -m pip install 'numpy>=1.26,<2'
gsplat_python -m pip install \
  'https://github.com/nerfstudio-project/gsplat/releases/download/v1.5.3/gsplat-1.5.3%2Bpt24cu124-cp310-cp310-linux_x86_64.whl' \
  'opencv-python-headless>=4.8,<4.12' 'scipy<2' imageio imageio-ffmpeg \
  pytorch-msssim==1.0.0 lpips==0.1.4 -e "$repo_root"

# Verify the compiled rasterizer and its backward pass on the selected CUDA device.
gsplat_python - <<'PY'
import torch
from gsplat import rasterization

device = "cuda"
xyz = torch.tensor([[0., 0., 3.]], device=device, requires_grad=True)
rgba, _, _ = rasterization(
    xyz, torch.tensor([[1., 0., 0., 0.]], device=device),
    torch.full((1, 3), 0.1, device=device), torch.full((1,), 0.5, device=device),
    torch.ones(1, 3, device=device), torch.eye(4, device=device)[None],
    torch.tensor([[[30., 0., 16.], [0., 30., 16.], [0., 0., 1.]]], device=device),
    32, 32, render_mode="RGB+ED",
)
rgba.sum().backward()
assert torch.isfinite(xyz.grad).all()
print(torch.cuda.get_device_name(), torch.__version__, "gsplat forward/backward OK")
PY
echo 'For a nonstandard Conda location, export WF_ENV_CMD_GSPLAT="conda run --no-capture-output -n gsplat python".'
