# Owner: Ashutosh - runs my part of SynthMotion in order, stops on the first error, prints the time per step.
#
#   cd code
#   powershell -ExecutionPolicy Bypass -File run_pipeline.ps1
#
# Needs step 1 (Milan) first: results\outputs\manifest\real_clips.csv and results\outputs\clips\real\*.npy
# Needs step 4 (Ziyi) before the pose check: results\outputs\synthetic\animatediff\qc.csv (already included).
# Finished work is reused: poses are cached and generation skips clips already in provenance.jsonl.
# Python comes from the active venv. To use another one:  $env:SYNTHMOTION_PY = "C:\path\to\python.exe"

Set-Location $PSScriptRoot
$Python = if ($env:SYNTHMOTION_PY) { $env:SYNTHMOTION_PY } else { "python" }
$env:PYTHONUTF8 = "1"
$env:PYTHONUNBUFFERED = "1"
$env:GLOG_minloglevel = "2"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"

if (-not (Test-Path "..\results\outputs\manifest\real_clips.csv")) {
    Write-Host "Step 1 output not found. Run Milan's step1_prepare_data.py first (see README)." -ForegroundColor Red
    exit 1
}

$Steps = @(
    @{ Label = "step 2   extract pose with MediaPipe";       Command = @("extract_pose.py") }
    @{ Label = "step 3   generate the 300 videos";           Command = @("generate_videos.py") }
    @{ Label = "step 3b  same pose, four prompts";           Command = @("generate_videos.py", "--same-pose-demo") }
    @{ Label = "step 3c  pose fidelity (PCK)";               Command = @("evaluate.py", "fidelity") }
    @{ Label = "step 3d  tables, figures, example videos";   Command = @("evaluate.py", "results") }
)

if (-not (Get-Command $Python -ErrorAction SilentlyContinue)) {
    Write-Host "Python not found: $Python. Activate the venv or set SYNTHMOTION_PY." -ForegroundColor Red
    exit 1
}

$Summary = @()
$Total = [System.Diagnostics.Stopwatch]::StartNew()
foreach ($Step in $Steps) {
    if ($Step.Label -like "step 3c*" -and -not (Test-Path "..\results\outputs\synthetic\animatediff\qc.csv")) {
        Write-Host "qc.csv not found. Run Ziyi's step4_quality_control.py first (see README)." -ForegroundColor Red
        exit 1
    }
    Write-Host ""
    Write-Host ">>> $(Get-Date -Format HH:mm:ss)  $($Step.Label)" -ForegroundColor Cyan
    $Clock = [System.Diagnostics.Stopwatch]::StartNew()
    $Command = $Step.Command
    & $Python @Command
    $Code = $LASTEXITCODE
    $Elapsed = $Clock.Elapsed.ToString("hh\:mm\:ss")
    $Summary += "{0}  {1}" -f $Elapsed, $Step.Label
    if ($Code -ne 0) {
        Write-Host "<<< FAILED after $Elapsed with exit code ${Code}: $($Step.Label)" -ForegroundColor Red
        Write-Host "Later steps were not run. Fix the problem and run this script again."
        exit 1
    }
    Write-Host "<<< finished in $Elapsed" -ForegroundColor Green
}

Write-Host ""
Write-Host "Time per step:"
$Summary | ForEach-Object { Write-Host "  $_" }
Write-Host "  $($Total.Elapsed.ToString('hh\:mm\:ss'))  total"
Write-Host "Tables and figures are in ..\results, example videos in ..\examples"
