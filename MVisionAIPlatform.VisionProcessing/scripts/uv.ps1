# Runs the project-local uv with every artifact (Python, cache, .venv) kept inside the project.
# uv has no config key for the managed-Python folder, so it is set through the environment here.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$uv = Join-Path $root '.tools/uv-env/Scripts/uv.exe'
if (-not (Test-Path $uv)) {
    throw "Project-local uv not found at $uv. Run scripts/bootstrap.ps1 first."
}
$env:UV_PYTHON_INSTALL_DIR = Join-Path $root '.tools/python'
Push-Location $root
try {
    & $uv @args
    $code = $LASTEXITCODE
}
finally {
    Pop-Location
}
exit $code
