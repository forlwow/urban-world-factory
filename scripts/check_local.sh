#!/usr/bin/env bash
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

python -m ruff check src tests scripts
python - <<'PY'
import subprocess

files = subprocess.check_output(['git', 'ls-files', '-z']).decode(errors='surrogateescape')
forbidden_extensions = (
    '.ply', '.usd', '.usdc', '.obj', '.stl', '.h5', '.hdf5', '.mcap', '.bag',
    '.mp4', '.onnx', '.pt', '.pth', '.ckpt', '.safetensors',
)
forbidden_files = [
    path for path in files.split('\0')
    if path.lower().endswith(forbidden_extensions)
    or (path.startswith('third_party/repos/') and not path.endswith('/.gitkeep'))
]
if forbidden_files:
    raise SystemExit('Forbidden tracked files:\n' + '\n'.join(forbidden_files))
print('Tracked file check passed.')
PY
python -m pytest -ra

export WM_DATA_ROOT
WM_DATA_ROOT=$(mktemp -d "${TMPDIR:-/tmp}/wf-local-checks.XXXXXXXX")
trap 'rm -rf -- "$WM_DATA_ROOT"' EXIT

wf() { python -m wf.core.cli "$@"; }
wf init-data-root
wf list-ops
for recipe in recipes/*.yaml recipes/benchmarks/*.yaml; do
    wf validate "$recipe"
done
wf run recipes/w1_cpu_smoke.yaml
