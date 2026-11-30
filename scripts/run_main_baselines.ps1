# Parallel runner for the main baseline experiment (Windows PowerShell).
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts/run_main_baselines.ps1 -Instance one_pass_60
#   powershell -ExecutionPolicy Bypass -File scripts/run_main_baselines.ps1 -Instance one_pass_100_k10
#   powershell -ExecutionPolicy Bypass -File scripts/run_main_baselines.ps1 -Instance one_pass_30_k3
#
# Print commands only:
#   powershell -ExecutionPolicy Bypass -File scripts/run_main_baselines.ps1 -Instance one_pass_60 -Plan
#
# One process per arm; after all arms finish, results are merged into
# results/baselines/<instance>/summary.md.

param(
    [Parameter(Mandatory = $true)]
    [string]$Instance,

    # Accept string[] and split on commas, so powershell -File does not treat
    # "-Arms V2,SA" as one literal argument.
    [string[]]$Evals = @("2000", "5000"),

    [string[]]$Seeds = @("0", "1", "2", "3", "4", "5", "6", "7", "8", "9"),

    [string[]]$Arms = @("GA", "ACO", "ABC", "SA", "V2"),

    [string]$OutRoot = "results/baselines",

    [switch]$Plan
)

$ErrorActionPreference = "Stop"

function Split-List([string[]]$Values) {
    return @(
        $Values |
            ForEach-Object { $_ -split ',' } |
            ForEach-Object { $_.Trim() } |
            Where-Object { $_ -ne "" }
    )
}

$Arms = Split-List $Arms
$Evals = @(Split-List $Evals | ForEach-Object { [int]$_ })
$Seeds = @(Split-List $Seeds | ForEach-Object { [int]$_ })

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$InstancePath = $Instance
if (-not [System.IO.Path]::IsPathRooted($InstancePath)) {
    $InstancePath = Join-Path $RepoRoot $InstancePath
}
if (-not (Test-Path $InstancePath)) {
    $Candidate = Join-Path (Join-Path $RepoRoot "data") "$Instance.json"
    if (Test-Path $Candidate) {
        $InstancePath = $Candidate
    }
}
if (-not (Test-Path $InstancePath)) {
    throw "Instance not found: $Instance"
}

$Name = [System.IO.Path]::GetFileNameWithoutExtension($InstancePath)
$OutDir = Join-Path (Join-Path $RepoRoot $OutRoot) $Name
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$env:PYTHONPATH = "src"
$env:PYTHONIOENCODING = "utf-8"
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"

$Python = (Get-Command python -ErrorAction Stop).Source
$StudyScript = Join-Path $RepoRoot "scripts\study_baselines.py"
$MergeScript = Join-Path $RepoRoot "scripts\merge_baseline_arms.py"

$Common = @(
    $StudyScript,
    "--instance", $InstancePath,
    "--regime", "no_home",
    "--evals"
) + $Evals + @(
    "--seeds"
) + $Seeds + @(
    "--bound", "no_home_mst"
)

$Processes = @()
foreach ($Arm in $Arms) {
    $ArmOut = Join-Path $OutDir $Arm
    New-Item -ItemType Directory -Force -Path $ArmOut | Out-Null
    $ArgList = $Common + @("--only", $Arm, "--out", $ArmOut)

    if ($Plan) {
        Write-Host ("{0} {1}" -f $Python, ($ArgList -join " "))
        continue
    }

    $LogOut = Join-Path $ArmOut "run.log"
    $LogErr = Join-Path $ArmOut "run.err.log"
    Write-Host ("[start] {0} -> {1}" -f $Arm, $ArmOut)
    $Processes += Start-Process -FilePath $Python -ArgumentList $ArgList `
        -WorkingDirectory $RepoRoot -NoNewWindow -PassThru `
        -RedirectStandardOutput $LogOut -RedirectStandardError $LogErr
}

if ($Plan) {
    Write-Host ""
    Write-Host ("merge: {0} {1} --dir {2}" -f $Python, $MergeScript, $OutDir)
    exit 0
}

$Missing = @()
foreach ($Process in $Processes) {
    $Process.WaitForExit()
}

foreach ($Arm in $Arms) {
    $StudyJson = Join-Path (Join-Path $OutDir $Arm) "study.json"
    if (-not (Test-Path $StudyJson)) {
        $Missing += $Arm
    }
}

if ($Missing.Count -gt 0) {
    Write-Host ("Missing study.json for: {0}; check run.err.log in each arm directory." -f ($Missing -join ", ")) -ForegroundColor Red
    exit 1
}

Write-Host ""
Write-Host ("[merge] {0}" -f $OutDir)
& $Python $MergeScript --dir $OutDir
exit $LASTEXITCODE
