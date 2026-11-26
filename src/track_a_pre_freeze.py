"""Track A group metrics and paired user-level bootstrap intervals."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = Path(
    os.environ.get(
        "RECOMMENDER_RESULTS_DIR",
        BASE_DIR / "results" / "pre_freeze",
    )
)
os.environ["RECOMMENDER_RESULTS_DIR"] = str(OUTPUT_DIR)
sys.path.insert(0, str(BASE_DIR / "src"))

from baseline_common import (  # noqa: E402
    RESULT_DIR,
    assert_training_integrity,
    load_data,
    make_user_groups,
)
from config import RANDOM_SEED  # noqa: E402
from mf_variants import EXPECTED_EVALUABLE_USERS  # noqa: E402


GROUPS = ["Low", "Medium", "High"]
MODELS = ["popularity", "mf", "tfidf_cbf", "hybrid", "item_knn"]
METRICS = ["Recall@10", "NDCG@10", "HitRate@10"]


def _read_user_metrics(path):
    frame = pd.read_csv(path, dtype={"user_id": str})
    required = {"user_id", "activity_group", *METRICS}
    missing = required - set(frame.columns)
    if missing:
        raise AssertionError(f"{path} lacks columns: {sorted(missing)}")
    if len(frame) != EXPECTED_EVALUABLE_USERS:
        raise AssertionError(
            f"{path}: expected {EXPECTED_EVALUABLE_USERS} users, got {len(frame)}."
        )
    return frame


def _bootstrap(values, samples):
    bootstrap_means = values[samples].mean(axis=1)
    return (
        float(values.mean()),
        float(np.percentile(bootstrap_means, 2.5)),
        float(np.percentile(bootstrap_means, 97.5)),
    )


def _delta(values, reference, samples):
    difference = values - reference
    bootstrap_means = difference[samples].mean(axis=1)
    return (
        float(difference.mean()),
        float(np.percentile(bootstrap_means, 2.5)),
        float(np.percentile(bootstrap_means, 97.5)),
    )


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_data()
    train, _, users, _, activity = data
    assert_training_integrity(train)
    if len(users) != EXPECTED_EVALUABLE_USERS:
        raise AssertionError("Unexpected validation warm user count.")

    selection_path = OUTPUT_DIR / "selected_configurations.json"
    if not selection_path.exists():
        raise FileNotFoundError(
            "Run src/mf_variants.py and src/pre_freeze_tuning.py first."
        )
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if selection["evaluable_users"] != EXPECTED_EVALUABLE_USERS:
        raise AssertionError("Selected configurations used an unexpected user count.")

    item_knn_path = RESULT_DIR / "item_knn_user_metrics.csv"
    if not item_knn_path.exists():
        subprocess.run(
            [sys.executable, str(BASE_DIR / "src" / "item_knn_baseline.py")],
            cwd=BASE_DIR,
            env=os.environ.copy(),
            check=True,
        )

    model_paths = {
        "popularity": RESULT_DIR / "pre_popularity_reference_user_metrics.csv",
        "mf": RESULT_DIR / f"mf_variant_{selection['best_mf']}_user_metrics.csv",
        "tfidf_cbf": RESULT_DIR / f"{selection['best_cbf']}_user_metrics.csv",
        "hybrid": RESULT_DIR / f"{selection['best_hybrid']}_user_metrics.csv",
        "item_knn": item_knn_path,
    }
    metrics_by_model = {
        model: _read_user_metrics(path)
        for model, path in model_paths.items()
    }

    expected_groups = (
        make_user_groups(activity)
        .set_index("user_id")["activity_group"]
        .astype(str)
    )
    evaluable_user_ids = set(users["user_id"].astype(str))
    rng = np.random.default_rng(RANDOM_SEED)
    output_rows = []
    for group in GROUPS:
        group_user_ids = sorted(
            user_id for user_id, value in expected_groups.items()
            if value == group and user_id in evaluable_user_ids
        )
        if not group_user_ids:
            raise AssertionError(f"No users in activity group {group}.")
        n_users = len(group_user_ids)
        samples = rng.integers(
            0,
            n_users,
            size=(1000, n_users),
        )
        grouped_values = {}
        for model, frame in metrics_by_model.items():
            subset = frame.set_index("user_id").loc[group_user_ids]
            grouped_values[model] = {
                metric: subset[metric].to_numpy(dtype=float)
                for metric in METRICS
            }
            if not (subset["activity_group"].astype(str) == group).all():
                raise AssertionError(f"{model} has inconsistent group labels.")

        for model in MODELS:
            row = {
                "activity_group": group,
                "model": model,
                "users": n_users,
                "bootstrap_resamples": 1000,
                "bootstrap_seed": RANDOM_SEED,
            }
            for metric in METRICS:
                mean, low, high = _bootstrap(
                    grouped_values[model][metric],
                    samples,
                )
                metric_slug = metric.replace("@", "_at_")
                row[metric_slug] = mean
                row[f"{metric_slug}_ci95_low"] = low
                row[f"{metric_slug}_ci95_high"] = high

            if model in ("tfidf_cbf", "hybrid"):
                for reference in ("mf", "popularity"):
                    for metric in METRICS:
                        difference, low, high = _delta(
                            grouped_values[model][metric],
                            grouped_values[reference][metric],
                            samples,
                        )
                        metric_slug = metric.replace("@", "_at_")
                        suffix = "mf" if reference == "mf" else "popularity"
                        row[f"delta_{metric_slug}_vs_{suffix}"] = difference
                        row[f"delta_{metric_slug}_vs_{suffix}_ci95_low"] = low
                        row[f"delta_{metric_slug}_vs_{suffix}_ci95_high"] = high
            output_rows.append(row)

    result = pd.DataFrame(output_rows)
    result.to_csv(OUTPUT_DIR / "track_a_by_group.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
