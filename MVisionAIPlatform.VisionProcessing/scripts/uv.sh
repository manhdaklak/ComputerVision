#!/usr/bin/env bash
# Runs the project-local uv with all state inside the project (see bootstrap.sh).
# uv has no config key for the managed-Python folder, so it is set here.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
uv="$root/.tools/uv-env/bin/uv"
if [[ ! -x "$uv" ]]; then
    echo "Project-local uv not found at $uv. Run scripts/bootstrap.sh first." >&2
    exit 1
fi
export UV_PYTHON_INSTALL_DIR="$root/.tools/python"
cd "$root"
exec "$uv" "$@"
