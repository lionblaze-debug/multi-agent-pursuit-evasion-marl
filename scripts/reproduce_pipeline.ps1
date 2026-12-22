<#
.SYNOPSIS
    End-to-end reproduction pipeline for the three archived generations.

.DESCRIPTION
    Prints (and with -Execute actually runs) the command sequence that produces
    the experiment results of this repository:

      stage 0  environment check + the three unit-test suites
      stage 1  code/train.py              trains the pursuer (red)  -> code/model
      stage 2  code2/train.py             trains the escaper (blue) -> code2/model
      stage 3  code3/transfer_checkpoint.py  lifts the code2 checkpoint into the
                                             64-ray lidar observation layout
      stage 4  code3/train.py             trains the lidar escaper -> code3/model
      stage 5  code3/pursuit_train.py     trains the lidar pursuer -> code3/model
      stage 6  code/test_matchup.py       evaluates the v2 escape model in the
                                             code2 environment
               code3/test_matchup.py      evaluates the v3 escape model in the
                                             lidar environment
      stage 7  scripts/index_results.py   regenerates results/index.*

    The pipeline is strictly sequential: stage 2 and stage 4 both load the
    pursuer checkpoint from code/model, so stage 1 has to finish first.

    ARGUMENT CONVENTIONS (verified by running the archived scripts):

      * train.py --output-tag TAG writes escape_TAG_last.zip and
        escape_vec_normalize_TAG_last.pkl into <generation>/model.
      * test_matchup.py --escape-model takes the stem (no extension), but
        --escape-vecnorm must include the .pkl extension.
      * transfer_checkpoint.py --source-model / --source-vecnorm take PATHS.
        A relative path resolves against the generation folder, not against
        the repository root, so absolute paths are used below.

    NOTE: there is no code2/test_matchup.py. The v2 escape model is evaluated
    by code/test_matchup.py, which imports the environment from code2/train.py
    and reads the checkpoints from code2/model.

.PARAMETER Execute
    Actually run the commands. Without it the script only prints them, which
    is the safe default because the training stages take hours.

.PARAMETER Timesteps
    Override the timestep budget for the training stages.

.PARAMETER EscapeModel
    Stem of the v2 escape checkpoint to evaluate, e.g. escape_repro_smoke_last.

.PARAMETER EscapeVecNorm
    File name of the matching VecNormalize statistics, including .pkl.

.PARAMETER LidarModel
    Stem of the transferred v3 escape checkpoint, e.g. escape_repro_smoke.

.PARAMETER LidarVecNorm
    File name of the matching VecNormalize statistics, including .pkl.

.EXAMPLE
    .\scripts\reproduce_pipeline.ps1
    .\scripts\reproduce_pipeline.ps1 -Execute -Timesteps 200000
#>
[CmdletBinding()]
param(
    [switch]$Execute,
    [int]$Timesteps = 0,
    [string]$EscapeModel = "escape_repro_smoke_last",
    [string]$EscapeVecNorm = "escape_vec_normalize_repro_smoke_last.pkl",
    [string]$LidarModel = "escape_repro_smoke",
    [string]$LidarVecNorm = "escape_vec_normalize_repro_smoke.pkl"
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

$srcModel = Join-Path $repoRoot ("code2\model\" + $EscapeModel + ".zip")
$srcNorm = Join-Path $repoRoot ("code2\model\" + $EscapeVecNorm)

Invoke-Step "stage 0a - environment check" $repoRoot "python scripts\verify_env.py"
Invoke-Step "stage 0b - unit tests (code)"  (Join-Path $repoRoot "code")  "python test_train_rules.py"
Invoke-Step "stage 0c - unit tests (code, aligned env)"  (Join-Path $repoRoot "code")  "python test_aligned_env.py"
Invoke-Step "stage 0d - unit tests (code2)" (Join-Path $repoRoot "code2") "python test_train_rules.py"
Invoke-Step "stage 0e - unit tests (code3)" (Join-Path $repoRoot "code3") "python test_lidar_env.py"

Invoke-Step "stage 1 - train pursuer (code)" (Join-Path $repoRoot "code") "python train.py"
Invoke-Step "stage 2 - train escaper (code2)" (Join-Path $repoRoot "code2") $train2
Invoke-Step "stage 3 - transfer code2 checkpoint to lidar (code3)" (Join-Path $repoRoot "code3") ("python transfer_checkpoint.py --source-model """ + $srcModel + """ --source-vecnorm """ + $srcNorm + """ --output-tag repro_smoke")
Invoke-Step "stage 4 - train lidar escaper (code3)" (Join-Path $repoRoot "code3") $train3
Invoke-Step "stage 5 - train lidar pursuer (code3)" (Join-Path $repoRoot "code3") $pursuit3
Invoke-Step "stage 6a - evaluate the v2 escape model (code env, code2/train.py)" (Join-Path $repoRoot "code") ("python test_matchup.py --episodes 64 --seed 26210 --test-mode escaper-vs-fixed-pursuer --escape-model " + $EscapeModel + " --escape-vecnorm " + $EscapeVecNorm + " --output-dir graph\repro")
Invoke-Step "stage 6b - evaluate the v3 escape model (code3 env, lidar layout)" (Join-Path $repoRoot "code3") ("python test_matchup.py --episodes 64 --seed 26210 --test-mode escaper-vs-fixed-pursuer --escape-model " + $LidarModel + " --escape-vecnorm " + $LidarVecNorm + " --output-dir graph\repro")
Invoke-Step "stage 7 - rebuild result index" $repoRoot "python scripts\index_results.py"

Write-Host ""
if ($Execute) {
    Write-Host "Pipeline finished." -ForegroundColor Green
}
else {
    Write-Host "Dry run complete. Re-run with -Execute to run the pipeline." -ForegroundColor Yellow
}
exit 0
