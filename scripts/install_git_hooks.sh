#!/usr/bin/env bash
# Install local pre-push git hook as a client-side guardrail preventing:
#   1. Deleting the `main` branch
#   2. Direct pushes to `main` (enforces PR workflow)
set -euo pipefail

HOOK_PATH="$(git rev-parse --git-dir)/hooks/pre-push"
cat > "${HOOK_PATH}" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail

ZERO_SHA="0000000000000000000000000000000000000000"
while read -r local_ref local_sha remote_ref remote_sha; do
  if [[ "${remote_ref}" == "refs/heads/main" ]]; then
    if [[ "${local_sha}" == "${ZERO_SHA}" ]]; then
      echo "BLOCKED: Deleting remote branch 'main' is forbidden." >&2
      exit 1
    fi
    echo "BLOCKED: Direct push to 'main' is forbidden. Create a feature branch and open a Pull Request." >&2
    exit 1
  fi
done
exit 0
EOF

chmod +x "${HOOK_PATH}"
echo "Installed local pre-push hook at ${HOOK_PATH}"
