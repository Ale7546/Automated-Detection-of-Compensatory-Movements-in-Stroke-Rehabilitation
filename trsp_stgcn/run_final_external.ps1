# Final model + external test (KIMORE, IRDS) on the Windows laptop, start to finish.
# Only run this after all 5 s4 seeds have finished: it stops by itself if they have not.
#   powershell -ExecutionPolicy Bypass -File run_final_external.ps1
# It can be started again after an interruption; finished parts are skipped.
param(
    [string]$Work = (Join-Path $HOME "trsp_gpu_test"),
    [string]$Paper = (Join-Path $HOME "Documents\Spatio-Temporal Graph Neural Networks with Explainable LLM Feedback for Automated Stroke Rehabilitation Assessment"),
    [string]$Branch = "claude/project-thread-766lnt"
)
$ErrorActionPreference = "Stop"
$Py      = Join-Path $Work "venv\Scripts\python.exe"
$Data    = Join-Path $Work "ws\data\processed"
$Weights = Join-Path $Work "ntu_pretrain\msgcn_ntu60.pt"
$Loso    = Join-Path $Work "results_screen\s4_ntu_s1\summary.json"
$Kimore  = Join-Path $Paper "external\KIMORE"
$Irds    = Join-Path $Paper "external\IRDS"
$Repo    = Join-Path $Work "repo_final"      # own copy, so the s4 run's code is never touched
$Ext     = Join-Path $Work "external_windows"
$Model   = Join-Path $Work "final_model"
$Out     = Join-Path $Work "external_results"

function Invoke-Python {
    # Python warnings go to stderr; with a redirected log, "Stop" would end the run on them
    $ErrorActionPreference = "Continue"
    & $Py @args
    if ($LASTEXITCODE -ne 0) { throw "This step failed: $($args[0]). Send the text above to Claude." }
}

Write-Host "== 1. Checks ==" -ForegroundColor Cyan
foreach ($p in @($Py, $Weights, $Loso, $Kimore, $Irds, (Join-Path $Data "X_9d.npy"))) {
    if (-not (Test-Path -LiteralPath $p)) { throw "Not found: $p" }
}
$n = (Get-Content -LiteralPath $Loso -Raw | ConvertFrom-Json).n_seeds
if ($n -lt 5) { throw "The s4 run has $n of 5 seeds in its summary. Wait until it has finished." }
Write-Host "s4 has all $n seeds."

Write-Host "== 2. Code ==" -ForegroundColor Cyan
if (-not (Test-Path -LiteralPath $Repo)) {
    $zip = Join-Path $Work "repo_final.zip"
    $tmp = Join-Path $Work "repo_final_tmp"
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    Invoke-WebRequest -UseBasicParsing "https://github.com/Ale7546/Automated-Detection-of-Compensatory-Movements-in-Stroke-Rehabilitation/archive/refs/heads/$Branch.zip" -OutFile $zip
    Expand-Archive -LiteralPath $zip -DestinationPath $tmp -Force
    Move-Item -LiteralPath (Get-ChildItem -LiteralPath $tmp -Directory | Select-Object -First 1).FullName -Destination $Repo
    Remove-Item -LiteralPath $tmp, $zip -Recurse -Force
}
$Code = Join-Path $Repo "trsp_stgcn"
Invoke-Python -m pip install -q scipy openpyxl

Write-Host "== 3. KIMORE and IRDS windows ==" -ForegroundColor Cyan
foreach ($d in @(@("kimore", $Kimore), @("irds", $Irds))) {
    $o = Join-Path $Ext $d[0]
    # skipped.csv is written last, so it marks a complete folder
    if (Test-Path -LiteralPath (Join-Path $o "skipped.csv")) { Write-Host "$($d[0]): done, skipping"; continue }
    Invoke-Python (Join-Path $Code "prepare_external.py") $d[0] --root $d[1] --out $o
}

Write-Host "== 4. Final model on all 19 subjects, 5 seeds ==" -ForegroundColor Cyan
Invoke-Python (Join-Path $Code "train_final.py") --config (Join-Path $Code "configs\s4_ntu_s1.json") --pretrained $Weights --data-dir $Data --loso-summary $Loso --out $Model

Write-Host "== 5. External test ==" -ForegroundColor Cyan
Invoke-Python (Join-Path $Code "eval_external.py") --model-dir (Join-Path $Model "s4_ntu_s1") --kimore (Join-Path $Ext "kimore") --irds (Join-Path $Ext "irds") --out $Out
Write-Host "DONE. Results: $Out\summary.md" -ForegroundColor Green
