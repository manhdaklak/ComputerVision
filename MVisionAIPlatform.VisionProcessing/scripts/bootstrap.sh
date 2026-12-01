#!/usr/bin/env bash
# Linux counterpart of bootstrap.ps1 (Kaggle, CI, servers). Everything stays inside the
# project folder:
#   .tools/uv-env    uv, installed with whatever python3 is on PATH
#   .tools/python    Python pinned in .python-version, managed by uv
#   .tools/uv-cache  download cache (uv.toml)
#   .venv            project virtualenv
# Usage: scripts/bootstrap.sh            then: scripts/uv.sh run pytest -q
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
uv_version="0.13.10"
uv_env="$root/.tools/uv-env"

if [[ ! -x "$uv_env/bin/uv" ]]; then
    python3 -m venv "$uv_env"
    "$uv_env/bin/python" -m pip install --disable-pip-version-check --quiet "uv==$uv_version"
fi

"$root/scripts/uv.sh" python install
"$root/scripts/uv.sh" sync
echo "Environment ready. Run tests with: scripts/uv.sh run pytest -q"
