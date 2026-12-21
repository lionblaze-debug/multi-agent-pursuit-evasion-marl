<#
.SYNOPSIS
    Recreate the local NumPy 1.26 compatibility overlay.

.DESCRIPTION
    The base conda environment ships NumPy 2.x, whose binary layout clashes
    with the TensorFlow stack installed in the same env. The training code
    additionally loads VecNormalize statistics that were pickled with NumPy
    1.x. Both problems are solved by shadowing NumPy with a 1.26.4 overlay
    placed on PYTHONPATH.

    IMPORTANT: the overlay is a cp39 build. It only works with a Python 3.9
    interpreter (the project was developed against Python 3.9.13). With a
    Python 3.10+ interpreter the overlay cannot be imported at all.

    The overlay is a build artifact and is git-ignored; it is recreated here
    so a fresh clone can reproduce the original runs.

.EXAMPLE
    .\setup_env.ps1
    .\setup_env.ps1 -Force   # rebuild even if the overlay already exists
#>
[CmdletBinding()]
param(
    [switch]$Force,
    [string]$OverlayDir = ".venv_np_full",
    [string]$NumpyVersion = "1.26.4"
)

$ErrorActionPreference = "Stop"

$repoRoot = $PSScriptRoot
$overlayPath = Join-Path $repoRoot $OverlayDir

if ((Test-Path (Join-Path $overlayPath "numpy")) -and -not $Force) {
    Write-Host "Overlay already present: $overlayPath" -ForegroundColor DarkGray
    Write-Host "Re-run with -Force to rebuild it."
    exit 0
}

if (-not $env:CONDA_DEFAULT_ENV) {
    Write-Host "No active conda environment detected - using the current interpreter." -ForegroundColor Yellow
}
else {
    Write-Host "conda environment: $env:CONDA_DEFAULT_ENV" -ForegroundColor DarkGray
}

Write-Host "Creating NumPy $NumpyVersion overlay in $overlayPath"

$ErrorActionPreference = "Continue"
& python -m pip install --upgrade pip 2>&1
& python -m pip install --target $overlayPath --no-deps "numpy==$NumpyVersion" 2>&1
$pipExitCode = $LASTEXITCODE
$ErrorActionPreference = "Stop"

if ($pipExitCode -ne 0) {
    throw "pip failed to build the NumPy overlay (exit $pipExitCode)"
}

Write-Host "Verifying overlay..." -ForegroundColor Cyan
$env:PYTHONPATH = $overlayPath
& python (Join-Path $PSScriptRoot "scripts\check_overlay.py")
if ($LASTEXITCODE -ne 0) {
    throw "the NumPy overlay did not activate (is the interpreter Python 3.9?)"
}

Write-Host "Overlay ready. Run .\scripts\verify_env.py to validate the full environment." -ForegroundColor Green
exit 0
