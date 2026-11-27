"""Compare regenerated CP2 experiment evidence with the prior pre-freeze run."""

import json
import os
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OLD_DIR = ROOT / "results" / "pre_freeze"
NEW_DIR = Path(os.environ["RECOMMENDER_RESULTS_DIR"]).resolve()
TOLERANCE = 1e-9
COMPARISONS = [
    ("mf_variant_results.csv", "configuration"),
    ("cbf_variant_results.csv", "configuration"),
    ("hybrid_variant_results.csv", "configuration"),
]


def _record(rows, artifact, key, field, old_value, new_value, runtime=False):
    if pd.isna(old_value) and pd.isna(new_value):
        delta = 0.0
    elif isinstance(old_value, (int, float)) and isinstance(new_value, (int, float)):
        delta = float(new_value) - float(old_value)
    else:
        delta = None
    if runtime:
        status = "EXPECTED_RUNTIME_VARIATION"
    elif delta is None:
        status = "MATCH" if old_value == new_value else "DIFF"
    else:
        status = "MATCH" if abs(delta) <= TOLERANCE else "DIFF"
    rows.append({
        "artifact": artifact,
        "configuration": key,
        "field": field,
        "pre_freeze": old_value,
        "cp2": new_value,
        "delta_cp2_minus_pre_freeze": delta,
        "status": status,
    })


def _compare_table(rows, filename, key_column, numeric_columns):
    old = pd.read_csv(OLD_DIR / filename)
    new = pd.read_csv(NEW_DIR / filename)
    if set(old[key_column].astype(str)) != set(new[key_column].astype(str)):
        raise AssertionError(f"{filename}: configuration keys differ.")
    old = old.set_index(key_column)
    new = new.set_index(key_column)
    for key in sorted(old.index.astype(str)):
        for column in numeric_columns:
            _record(
                rows,
                filename,
                key,
                column,
                float(old.loc[key, column]),
                float(new.loc[key, column]),
            )


def _compare_tuning_log(rows):
    filename = "tuning_log.csv"
    old = pd.read_csv(OLD_DIR / filename, dtype={"parameter": str})
    new = pd.read_csv(NEW_DIR / filename, dtype={"parameter": str})
    keys = ["model", "parameter"]
    if old.duplicated(keys).any() or new.duplicated(keys).any():
        raise AssertionError("Tuning log has duplicate model/parameter records.")
    old = old.set_index(keys).sort_index()
    new = new.set_index(keys).sort_index()
    if not old.index.difference(new.index).empty:
        raise AssertionError("Tuning log is missing pre-freeze model/parameter rows.")
    extra_rows = new.index.difference(old.index)
    if len(extra_rows) != 4 or any(
        not model.startswith("hybrid_ablation_") for model, _ in extra_rows
    ):
        raise AssertionError(
            "Tuning log must contain only the four declared Hybrid ablation "
            "rows in addition to the pre-freeze rows."
        )
    for key in old.index:
        label = f"{key[0]} | {key[1]}"
        for field in ("Recall@10", "NDCG@10"):
            _record(
                rows,
                filename,
                label,
                field,
                float(old.loc[key, field]),
                float(new.loc[key, field]),
            )
        _record(
            rows,
            filename,
            label,
            "time_seconds",
            float(old.loc[key, "time_seconds"]),
            float(new.loc[key, "time_seconds"]),
            runtime=True,
        )


def _compare_selection(rows):
    filename = "selected_configurations.json"
    old = json.loads((OLD_DIR / filename).read_text(encoding="utf-8"))
    new = json.loads((NEW_DIR / filename).read_text(encoding="utf-8"))
    for key in sorted(set(old) & set(new)):
        _record(rows, filename, "selection", key, old[key], new[key])


def main():
    if not OLD_DIR.is_dir() or not NEW_DIR.is_dir():
        raise FileNotFoundError("Both pre_freeze and cp2 result directories are required.")
    rows = []
    for filename, key in COMPARISONS:
        old = pd.read_csv(OLD_DIR / filename)
        numeric = [
            column for column in old.select_dtypes(include="number").columns
        ]
        _compare_table(rows, filename, key, numeric)

    old_ci = pd.read_csv(OLD_DIR / "pre_freeze_paired_bootstrap_ci.csv")
    new_ci = pd.read_csv(NEW_DIR / "pre_freeze_paired_bootstrap_ci.csv")
    ci_keys = ["model", "old_configuration", "best_configuration", "metric"]
    old_ci = old_ci.set_index(ci_keys).sort_index()
    new_ci = new_ci.set_index(ci_keys).sort_index()
    if not old_ci.index.equals(new_ci.index):
        raise AssertionError("Paired bootstrap CI keys differ.")
    for key in old_ci.index:
        for field in [
            "users", "new_minus_old", "ci95_low", "ci95_high",
            "bootstrap_resamples", "seed",
        ]:
            _record(
                rows,
                "pre_freeze_paired_bootstrap_ci.csv",
                " | ".join(str(part) for part in key),
                field,
                float(old_ci.loc[key, field]),
                float(new_ci.loc[key, field]),
            )
    _compare_tuning_log(rows)
    _compare_selection(rows)

    output = pd.DataFrame(rows)
    output.to_csv(NEW_DIR / "pre_freeze_comparison.csv", index=False)
    differences = output.loc[output["status"] == "DIFF"]
    print(f"Compared numeric/configuration fields: {len(output)}")
    print(f"Differences beyond tolerance {TOLERANCE:g}: {len(differences)}")
    print(f"Comparison report: {NEW_DIR / 'pre_freeze_comparison.csv'}")
    if not differences.empty:
        print(differences.to_string(index=False))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
