<#
.SYNOPSIS
    End-to-end reproduction pipeline for the three archived generations.

.DESCRIPTION
    Prints (and with -Execute actually runs) the command sequence that produced
    the committed experiment results:

      stage 0  environment + unit tests
      stage 1  code/train.py          trains the pursuer (red) into code/model
      stage 2  code2/train.py         trains the escaper (blue) against it
      stage 3  code3/transfer_checkpoint.py   lifts the code2 checkpoint into
                                            the 64-ray lidar observation layout
      stage 4  code3/train.py         trains the lidar escaper
      stage 5  code3/pursuit_train.py trains the lidar pursuer
      stage 6  test_matchup.py        evaluates every generation and writes
                                            results into <generation>/graph
      stage 7  scripts/index_results.py      regenerates results/index.*

    The pipeline is intentionally sequential: code2 and code3 both load the
    pursuer checkpoint from code/model, so stage 1 must finish first.

.PARAMETER Execute
    Actually run the commands. Without it the script only prints them, which
    is the safe default because the training stages take hours.

.PARAMETER Timesteps
    Override the timestep budget for the training stages.

.EXAMPLE
    .\scripts\reproduce_pipeline.ps1
    .\scripts\reproduce_pipeline.ps1 -Execute -Timesteps 200000
#>
[CmdletBinding()]
param(
    [switch]$Execute,
    [int]$Timesteps = 0
)

$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot

function Invoke-Step {
    param(
        [string]$Title,
        [string]$WorkingDir,
        [string]$Command
    )

    Write-Host ""
    Write-Host ("=== " + $Title + " ===") -ForegroundColor Cyan
    Write-Host ("    cd " + $WorkingDir) -ForegroundColor DarkGray
    Write-Host ("    " + $Command) -ForegroundColor DarkGray

    if (-not $Execute) {
        Write-Host "    (dry run - pass -Execute to run)" -ForegroundColor Yellow
        return
    }

    Push-Location $WorkingDir
    try {
        # Merge stderr into stdout: the training code emits TensorFlow and
        # pandas warnings on stderr during a normal run.
        $ErrorActionPreference = "Continue"
        Invoke-Expression ($Command + " 2>&1")
        $stepExitCode = $LASTEXITCODE
        $ErrorActionPreference = "Stop"
        if ($stepExitCode -ne 0) {
            throw ("step failed with exit code " + $stepExitCode + ": " + $Command)
        }
    }
    finally {
        Pop-Location
        $ErrorActionPreference = "Stop"
    }
}

$ts = $Timesteps
$train2 = "python train.py"
$train3 = "python train.py"
$pursuit3 = "python pursuit_train.py"
if ($ts -gt 0) {
    $train2 = "python train.py --timesteps " + $ts
    $train3 = "python train.py --timesteps " + $ts
    $pursuit3 = "python pursuit_train.py --timesteps " + $ts
}

Invoke-Step "stage 0a - environment check" $repoRoot "python scripts\verify_env.py"
Invoke-Step "stage 0b - unit tests (code)"  (Join-Path $repoRoot "code")  "python test_train_rules.py"
Invoke-Step "stage 0c - unit tests (code2)" (Join-Path $repoRoot "code2") "python test_train_rules.py"
Invoke-Step "stage 0d - unit tests (code3)" (Join-Path $repoRoot "code3") "python test_lidar_env.py"

Invoke-Step "stage 1 - train pursuer (code)" (Join-Path $repoRoot "code") "python train.py"
Invoke-Step "stage 2 - train escaper (code2)" (Join-Path $repoRoot "code2") $train2
Invoke-Step "stage 3 - transfer code2 checkpoint to lidar (code3)" (Join-Path $repoRoot "code3") "python transfer_checkpoint.py"
Invoke-Step "stage 4 - train lidar escaper (code3)" (Join-Path $repoRoot "code3") $train3
Invoke-Step "stage 5 - train lidar pursuer (code3)" (Join-Path $repoRoot "code3") $pursuit3
Invoke-Step "stage 6a - evaluate (code)"  (Join-Path $repoRoot "code")  "python test_matchup.py --episodes 64 --seed 26210 --output-dir graph\reproduce"
Invoke-Step "stage 6b - evaluate (code2)" (Join-Path $repoRoot "code2") "python test_matchup.py --episodes 64 --seed 26210 --output-dir graph\reproduce"
Invoke-Step "stage 6c - evaluate (code3)" (Join-Path $repoRoot "code3") "python test_matchup.py --episodes 64 --seed 26210 --output-dir graph\reproduce"
Invoke-Step "stage 7 - rebuild result index" $repoRoot "python scripts\index_results.py"

Write-Host ""
if ($Execute) {
    Write-Host "Pipeline finished." -ForegroundColor Green
}
else {
    Write-Host "Dry run complete. Re-run with -Execute to run the pipeline." -ForegroundColor Yellow
}
exit 0
