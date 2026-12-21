<#
.SYNOPSIS
    Run any script from one of the three generations with the correct environment.

.DESCRIPTION
    Resolves the NumPy 1.26 compatibility overlay, pins the single-threaded
    BLAS settings used by the original experiments, then executes the requested
    script from inside the generation folder (so that PROJECT_DIR resolves to
    the repository root and sibling folders such as code/model are found).

    The script is launched through scripts/_run.py, which imports MuJoCo
    before PyTorch. On Windows the opposite order makes the MuJoCo DLL fail
    to initialise (WinError 1114).

    stderr of the child process is merged into stdout, so warnings do not
    abort the run and the transcript stays readable.

.PARAMETER Generation
    code, code2 or code3.

.PARAMETER Script
    Script file name inside the generation folder, e.g. train.py.

.PARAMETER ScriptArgs
    Arguments forwarded verbatim to the script.

.EXAMPLE
    .\run.ps1 code3 test_lidar_env.py
    .\run.ps1 code2 train.py --timesteps 200000 --output-tag smoke
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("code", "code2", "code3")]
    [string]$Generation,

    [Parameter(Mandatory = $true)]
    [string]$Script,

    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ScriptArgs
)

$ErrorActionPreference = "Stop"

$repoRoot = $PSScriptRoot
$overlayPath = Join-Path $repoRoot ".venv_np_full"

if (-not (Test-Path (Join-Path $overlayPath "numpy"))) {
    throw "NumPy compatibility overlay not found: $overlayPath. Run .\setup_env.ps1 first."
}

$genDir = Join-Path $repoRoot $Generation
if (-not (Test-Path $genDir)) {
    throw "Unknown generation folder: $genDir"
}

$scriptPath = Join-Path $genDir $Script
if (-not (Test-Path $scriptPath)) {
    throw "Script not found: $scriptPath"
}

$launcher = Join-Path $repoRoot "scripts\_run.py"
if (-not (Test-Path $launcher)) {
    throw "Launcher not found: $launcher"
}

$env:PYTHONPATH = $overlayPath
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:NUMEXPR_NUM_THREADS = "1"

$scriptExitCode = 1
$argText = ($ScriptArgs -join " ")
Push-Location $genDir
try {
    Write-Host "[run] $Generation / $Script $argText" -ForegroundColor Cyan
    # Native stderr must not terminate the script: the training and test code
    # emit TensorFlow / pandas warnings on stderr during a normal run.
    $ErrorActionPreference = "Continue"
    & python $launcher $Script @ScriptArgs 2>&1
    $scriptExitCode = $LASTEXITCODE
}
finally {
    Pop-Location
    $ErrorActionPreference = "Stop"
}

exit $scriptExitCode
