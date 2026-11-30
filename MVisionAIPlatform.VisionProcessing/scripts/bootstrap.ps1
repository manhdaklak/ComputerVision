# Builds the whole development environment inside the project folder:
#   .tools/uv-env    uv itself, installed from PyPI with any existing Python
#   .tools/python    Python version pinned in .python-version, managed by uv
#   .tools/uv-cache  uv download cache (set in uv.toml)
#   .venv            project virtualenv with runtime and dev dependencies
param(
    # Any Python >= 3.8 on PATH, used only once to install uv.
    [string]$BootstrapPython = 'python'
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$uvEnv = Join-Path $root '.tools/uv-env'
$uvVersion = '0.13.10'

if (-not (Test-Path (Join-Path $uvEnv 'Scripts/uv.exe'))) {
    & $BootstrapPython -m venv $uvEnv
    if ($LASTEXITCODE -ne 0) { throw "Creating $uvEnv with '$BootstrapPython' failed." }
    & (Join-Path $uvEnv 'Scripts/python.exe') -m pip install --disable-pip-version-check "uv==$uvVersion"
    if ($LASTEXITCODE -ne 0) { throw "Installing uv $uvVersion failed." }
}

$uvScript = Join-Path $PSScriptRoot 'uv.ps1'
& $uvScript python install
if ($LASTEXITCODE -ne 0) { throw 'Installing the managed Python failed.' }
& $uvScript sync
if ($LASTEXITCODE -ne 0) { throw 'uv sync failed.' }

Write-Host 'Environment ready. Run tests with: ./scripts/uv.ps1 run pytest'
