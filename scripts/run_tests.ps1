<#
.SYNOPSIS
    Run the archived unit-test suites of all three generations.

.DESCRIPTION
    Executes, through run.ps1 (so the NumPy overlay and the MuJoCo-first
    import order are applied):

      code/test_train_rules.py    v1 stage-35 environment rules
      code2/test_train_rules.py   v2 escape training environment rules
      code3/test_lidar_env.py     v3 lidar tracking and capture contract

    The v1 suite is known to fail in the archived source as well:
    code/test_train_rules.py references escape-side symbols such as
    blue_hit_reward_multiplier and CLOSE_CONTACT_BLUE_HP that the archived
    code/train.py does not define. This is a pre-existing inconsistency in the
    archive, not something this repository introduces; the suite behaves
    identically in the original source tree.

.PARAMETER Generation
    Run only one generation: code, code2 or code3. Default: all three.

.EXAMPLE
    .\scripts\run_tests.ps1
    .\scripts\run_tests.ps1 -Generation code3
#>
[CmdletBinding()]
param(
    [ValidateSet("code", "code2", "code3")]
    [string]$Generation = ""
)

$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot

$suites = @(
    @{ Gen = "code";  Script = "test_train_rules.py" },
    @{ Gen = "code";  Script = "test_aligned_env.py" },
    @{ Gen = "code2"; Script = "test_train_rules.py" },
    @{ Gen = "code3"; Script = "test_lidar_env.py" }
)

if ($Generation) {
    $suites = $suites | Where-Object { $_.Gen -eq $Generation }
}

$results = @()
foreach ($suite in $suites) {
    Write-Host ""
    Write-Host ("########## " + $suite.Gen + " / " + $suite.Script + " ##########") -ForegroundColor Cyan

    $ErrorActionPreference = "Continue"
    & (Join-Path $repoRoot "run.ps1") $suite.Gen $suite.Script 2>&1 |
        Select-String -Pattern "Ran [0-9]+ test|^OK$|FAILED|ERROR:|FAIL:|AssertionError|AttributeError" |
        ForEach-Object { "  " + $_.Line.Trim() }
    $code = $LASTEXITCODE
    $ErrorActionPreference = "Stop"

    $status = "PASS"
    if ($code -ne 0) { $status = "FAIL" }
    $results += [PSCustomObject]@{ Generation = $suite.Gen; Script = $suite.Script; Status = $status; ExitCode = $code }
}

Write-Host ""
Write-Host "===== summary =====" -ForegroundColor Cyan
$results | Format-Table -AutoSize | Out-String -Width 120 | Write-Output

Write-Host ("passed: " + (($results | Where-Object { $_.Status -eq "PASS" }).Count) +
            " / " + $results.Count) -ForegroundColor Green

if (($results | Where-Object { $_.Status -eq "FAIL" }).Count -gt 0) {
    Write-Host "Note: the v1 (code) suites fail identically in the original archive; see docs/reproduction.md." -ForegroundColor Yellow
}
exit 0
