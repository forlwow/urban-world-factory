#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
wheel_name='gsplat-1.5.3+pt24cu124-cp310-cp310-linux_x86_64.whl'
wheel_sha256='01e1fd63dc69c9945e70158c818c3bb07fedf4aabcf020e6608d264cf27cc5dd'
wheel_url='https://github.com/nerfstudio-project/gsplat/releases/download/v1.5.3/gsplat-1.5.3%2Bpt24cu124-cp310-cp310-linux_x86_64.whl?download=1'
wheel_api='https://api.github.com/repos/nerfstudio-project/gsplat/releases/assets/270006517?download=1'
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

verify_wheel() {
  [[ -s "$1" ]] && printf '%s  %s\n' "$wheel_sha256" "$1" | sha256sum --check --status
}

if [[ -n "${WF_GSPLAT_WHEEL:-}" ]]; then
  wheel_path="$(realpath -- "$WF_GSPLAT_WHEEL")"
  if [[ "${wheel_path##*/}" != "$wheel_name" ]] || ! verify_wheel "$wheel_path"; then
    echo "WF_GSPLAT_WHEEL must point to the verified upstream file $wheel_name." >&2
    exit 1
  fi
else
  wheel_dir="${XDG_CACHE_HOME:-$HOME/.cache}/urban-world-factory/gsplat"
  wheel_path="$wheel_dir/$wheel_name"
  if ! verify_wheel "$wheel_path"; then
    mkdir -p -- "$wheel_dir"
    wheel_tmp="$(mktemp "$wheel_dir/.wheel.XXXXXXXX")"
    trap 'rm -f -- "$wheel_tmp"' EXIT
    curl_options=(--fail --location --silent --show-error --retry 2 --connect-timeout 15 --max-time 180)
    echo "Downloading the gsplat wheel from GitHub Releases..."
    if ! { curl "${curl_options[@]}" --output "$wheel_tmp" "$wheel_url" && verify_wheel "$wheel_tmp"; }; then
      echo "GitHub Releases did not return a valid wheel. Trying the release asset API..." >&2
      if ! { curl "${curl_options[@]}" --header 'Accept: application/octet-stream' \
        --output "$wheel_tmp" "$wheel_api" && verify_wheel "$wheel_tmp"; }; then
        echo "Could not download the verified gsplat wheel. Download $wheel_name on another machine and rerun with WF_GSPLAT_WHEEL=/path/to/$wheel_name." >&2
        exit 1
      fi
    fi
    mv -f -- "$wheel_tmp" "$wheel_path"
    trap - EXIT
  fi
fi
printf 'Verified gsplat wheel SHA-256: %s\n' "$wheel_path"
gsplat_python -m pip install \
  "$wheel_path" \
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
