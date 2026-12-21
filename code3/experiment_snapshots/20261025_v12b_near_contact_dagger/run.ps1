$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$numpyOverlay = Join-Path $projectRoot ".venv_np_full"
if (-not (Test-Path (Join-Path $numpyOverlay "numpy"))) {
    throw "NumPy 1.26 compatibility overlay not found: $numpyOverlay"
}

# The base Anaconda environment contains NumPy 2.x binaries that are
# incompatible with its TensorFlow stack. Keep the overlay local to this repo.
$env:PYTHONPATH = $numpyOverlay
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
& python @args
exit $LASTEXITCODE
