#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

step() {
    local name="$1"
    shift
    local started=$SECONDS
    printf '\n=== %s ===\n' "$name"
    if "$@"; then
        printf 'Completed in %ss\n' "$((SECONDS - started))"
    else
        local status=$?
        printf 'FAILED after %ss (exit %s): %s\n' \
            "$((SECONDS - started))" "$status" "$name" >&2
        exit "$status"
    fi
}

step "Create clean .venv" python -m venv --clear .venv
if [[ -x "$ROOT/.venv/bin/python" ]]; then
    VENV_PYTHON="$ROOT/.venv/bin/python"
elif [[ -x "$ROOT/.venv/Scripts/python.exe" ]]; then
    VENV_PYTHON="$ROOT/.venv/Scripts/python.exe"
else
    echo "Virtualenv Python was not created in .venv" >&2
    exit 1
fi
step "Install pinned requirements" "$VENV_PYTHON" -m pip install -r requirements.txt

export RECOMMENDER_RESULTS_DIR=results/cp2
step "Run tests" "$VENV_PYTHON" -m pytest -q
step "Training-only EDA" "$VENV_PYTHON" src/eda_train_only.py --output-dir results/cp2/eda_train
step "Popularity baseline" "$VENV_PYTHON" src/popularity_baseline.py
step "MF baseline" "$VENV_PYTHON" src/mf_baseline.py
step "Item-kNN baseline" "$VENV_PYTHON" src/item_knn_baseline.py
step "TF-IDF CBF baseline" "$VENV_PYTHON" src/tfidf_cbf_baseline.py
step "Hybrid baseline" "$VENV_PYTHON" src/hybrid_baseline.py
step "Baseline sanity check" "$VENV_PYTHON" scripts/sanity_check_baselines.py --output-dir results/cp2/sanity
step "MF variants" "$VENV_PYTHON" src/mf_variants.py
step "Pre-freeze tuning" "$VENV_PYTHON" src/pre_freeze_tuning.py
step "Legacy pre-freeze group metrics" "$VENV_PYTHON" src/track_a_pre_freeze.py
step "Compare regenerated pre-freeze evidence" "$VENV_PYTHON" scripts/compare_cp2_pre_freeze.py
step "Track A context" "$VENV_PYTHON" src/track_a_cp2.py
step "Hybrid ablation" "$VENV_PYTHON" src/hybrid_ablation.py
step "Export freeze configuration" "$VENV_PYTHON" scripts/export_freeze_config.py

printf '\nAll CP2 steps completed. Outputs: results/cp2/\n'
