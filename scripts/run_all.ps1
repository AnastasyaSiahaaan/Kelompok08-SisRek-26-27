$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

function Invoke-Step {
    param(
        [Parameter(Mandatory = $true)][string]$Name,
        [Parameter(Mandatory = $true)][scriptblock]$Action
    )
    $start = Get-Date
    Write-Host "`n=== $Name ==="
    try {
        & $Action
        if ($LASTEXITCODE -ne 0) {
            throw "$Name failed with exit code $LASTEXITCODE"
        }
    }
    catch {
        $elapsed = (Get-Date) - $start
        Write-Host ("FAILED after {0:N1}s: {1}" -f $elapsed.TotalSeconds, $_)
        exit 1
    }
    $elapsed = (Get-Date) - $start
    Write-Host ("Completed in {0:N1}s" -f $elapsed.TotalSeconds)
}

$systemPython = (Get-Command python -ErrorAction Stop).Source
Invoke-Step "Create clean .venv" {
    & $systemPython -m venv --clear .venv
}
$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    throw "Virtualenv Python was not created at $python"
}
Invoke-Step "Install pinned requirements" {
    & $python -m pip install -r requirements.txt
}

$env:RECOMMENDER_RESULTS_DIR = "results/cp2"
Invoke-Step "Run tests" {
    & $python -m pytest -q
}
Invoke-Step "Training-only EDA" {
    & $python src\eda_train_only.py --output-dir results\cp2\eda_train
}
Invoke-Step "Popularity baseline" {
    & $python src\popularity_baseline.py
}
Invoke-Step "MF baseline" {
    & $python src\mf_baseline.py
}
Invoke-Step "Item-kNN baseline" {
    & $python src\item_knn_baseline.py
}
Invoke-Step "TF-IDF CBF baseline" {
    & $python src\tfidf_cbf_baseline.py
}
Invoke-Step "Hybrid baseline" {
    & $python src\hybrid_baseline.py
}
Invoke-Step "Baseline sanity check" {
    & $python scripts\sanity_check_baselines.py --output-dir results\cp2\sanity
}
Invoke-Step "MF variants" {
    & $python src\mf_variants.py
}
Invoke-Step "Pre-freeze tuning" {
    & $python src\pre_freeze_tuning.py
}
Invoke-Step "Legacy pre-freeze group metrics" {
    & $python src\track_a_pre_freeze.py
}
Invoke-Step "Compare regenerated pre-freeze evidence" {
    & $python scripts\compare_cp2_pre_freeze.py
}
Invoke-Step "Track A context" {
    & $python src\track_a_cp2.py
}
Invoke-Step "Hybrid ablation" {
    & $python src\hybrid_ablation.py
}
Invoke-Step "Export freeze configuration" {
    & $python scripts\export_freeze_config.py
}
Write-Host "`nAll CP2 steps completed. Outputs: results/cp2/"
