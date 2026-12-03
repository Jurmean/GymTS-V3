#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:$PYTHONPATH}"

if [ -d "$HOME/GymTS-V2/harbor-runtime" ]; then
  export PATH="$HOME/GymTS-V2/harbor-runtime:$PATH"
fi

HARBOR_BIN="${HARBOR_BIN:-$HOME/GymTS-V2/harbor/.venv/bin/harbor}"
if ! command -v "$HARBOR_BIN" >/dev/null 2>&1; then
  HARBOR_BIN="harbor"
fi

exec "$HARBOR_BIN" "$@"
