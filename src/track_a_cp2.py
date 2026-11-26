"""Track A group context and paired-bootstrap model comparisons."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = Path(
    os.environ.get("RECOMMENDER_RESULTS_DIR", ROOT / "results" / "cp2")
)
os.environ["RECOMMENDER_RESULTS_DIR"] = str(OUTPUT_DIR)

from baseline_common import (  # noqa: E402
    EXPECTED_WARM_CANDIDATES,
    assert_same_candidates,
    assert_training_integrity,
    load_data,
    make_user_groups,
)
from config import RANDOM_SEED  # noqa: E402


GROUPS = ["Low", "Medium", "High"]
MODELS = ["Popularity", "MF", "CBF", "Hybrid", "Item-kNN"]
METRICS = ["Recall@10", "NDCG@10", "HitRate@10"]
BOOTSTRAP_RESAMPLES = 1_000
EXPECTED_EVALUABLE_USERS = 11_659


def _read_model_metrics(model_key, expected_users):
    path = OUTPUT_DIR / f"{model_key}_user_metrics.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing generated model metrics: {path}")
    frame = pd.read_csv(path, dtype={"user_id": str})
    required = {"user_id", "Recall@10", "NDCG@10", "HitRate@10"}
    if not required.issubset(frame.columns):
        raise ValueError(f"{path} lacks required metric columns.")
    if frame["user_id"].duplicated().any():
        raise AssertionError(f"{path} contains duplicate user metrics.")
    if not set(frame["user_id"]).issubset(expected_users):
        raise AssertionError(f"{path} contains users outside the warm evaluation set.")
    return frame.set_index("user_id")


def _bootstrap(values, samples):
    means = values[samples].mean(axis=1)
    return (
        float(values.mean()),
        float(np.percentile(means, 2.5)),
        float(np.percentile(means, 97.5)),
    )


def _add_metric_columns(row, prefix, metric_values, samples):
    for metric, values in metric_values.items():
        mean, low, high = _bootstrap(values, samples)
        column = metric.replace("@", "_at_").lower()
        row[f"{prefix}{column}"] = mean
        row[f"{prefix}{column}_ci95_low"] = low
        row[f"{prefix}{column}_ci95_high"] = high


def main():
    train, validation, users, candidates, activity = load_data()
    assert_training_integrity(train)
    assert_same_candidates(candidates, candidates)
    if len(users) != EXPECTED_EVALUABLE_USERS:
        raise AssertionError(
            f"Expected {EXPECTED_EVALUABLE_USERS} evaluable users, got {len(users)}."
        )

    selection_path = OUTPUT_DIR / "selected_configurations.json"
    if not selection_path.is_file():
        raise FileNotFoundError(
            "Run src/mf_variants.py and src/pre_freeze_tuning.py first."
        )
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    model_keys = {
        "Popularity": "pre_popularity_reference",
        "MF": f"mf_variant_{selection['best_mf']}",
        "CBF": selection["best_cbf"],
        "Hybrid": selection["best_hybrid"],
        "Item-kNN": "item_knn",
    }

    evaluable_ids = set(users["user_id"].astype(str))
    user_groups = (
        make_user_groups(activity)
        .set_index("user_id")["activity_group"]
        .astype(str)
    )
    group_map = user_groups.to_dict()
    train = train.copy()
    train["user_id"] = train["user_id"].astype(str)
    train["item_id"] = train["item_id"].astype(str)
    validation = validation.copy()
    validation["user_id"] = validation["user_id"].astype(str)
    validation["item_id"] = validation["item_id"].astype(str)
    candidate_ids = set(candidates["item_id"].astype(str))
    seen_by_user = train.groupby("user_id")["item_id"].apply(set).to_dict()
    relevant_by_user = {}
    relevant_rows = validation.loc[
        validation["rating"].ge(4)
        & validation["user_id"].isin(evaluable_ids)
        & validation["item_id"].isin(candidate_ids)
    ]
    for user_id, frame in relevant_rows.groupby("user_id"):
        relevant_by_user[user_id] = (
            set(frame["item_id"].astype(str)) - seen_by_user.get(user_id, set())
        )
    relevant_by_user = {
        user_id: relevant_by_user.get(user_id, set())
        for user_id in evaluable_ids
    }

    positive_counts = (
        train.loc[train["rating"].ge(4)]
        .groupby("item_id")
        .size()
        .to_dict()
    )
    positive_item_ids = set(positive_counts)
    unreachable_knn_items = candidate_ids - positive_item_ids
    if len(unreachable_knn_items) != EXPECTED_WARM_CANDIDATES - len(positive_item_ids):
        raise AssertionError("Unexpected count of Item-kNN-unreachable candidates.")

    metrics_by_model = {
        model: _read_model_metrics(key, evaluable_ids)
        for model, key in model_keys.items()
    }
    relevant_user_ids = {
        user_id for user_id, items in relevant_by_user.items() if items
    }
    for model, frame in metrics_by_model.items():
        if set(frame.index) != relevant_user_ids:
            raise AssertionError(
                f"{model} metric users do not match users with warm relevant targets."
            )

    rng = np.random.default_rng(RANDOM_SEED)
    rows = []
    for group in GROUPS:
        group_users = sorted(
            user_id for user_id in evaluable_ids
            if group_map.get(user_id) == group
        )
        group_target_counts = np.asarray(
            [len(relevant_by_user[user_id]) for user_id in group_users],
            dtype=float,
        )
        target_pairs = [
            (user_id, item_id)
            for user_id in group_users
            for item_id in relevant_by_user[user_id]
        ]
        target_popularity = [
            positive_counts.get(item_id, 0)
            for _, item_id in target_pairs
        ]
        target_users = [
            user_id for user_id in group_users if relevant_by_user[user_id]
        ]
        users_with_unreachable_target = sum(
            bool(relevant_by_user[user_id] & unreachable_knn_items)
            for user_id in target_users
        )
        group_context = {
            "activity_group": group,
            "users": len(group_users),
            "mean_relevant_items_per_user": float(group_target_counts.mean()),
            "median_relevant_items_per_user": float(np.median(group_target_counts)),
            "users_with_relevant_targets": len(target_users),
            "mean_target_train_positive_interactions": (
                float(np.mean(target_popularity)) if target_popularity else np.nan
            ),
            "users_with_knn_unreachable_target": users_with_unreachable_target,
            "proportion_users_with_knn_unreachable_target": (
                users_with_unreachable_target / len(target_users)
                if target_users else np.nan
            ),
        }

        group_relevant_users = [user_id for user_id in group_users if user_id in relevant_user_ids]
        if not group_relevant_users:
            raise AssertionError(f"No metric users in activity group {group}.")
        samples = rng.integers(
            0,
            len(group_relevant_users),
            size=(BOOTSTRAP_RESAMPLES, len(group_relevant_users)),
        )
        by_model_values = {}
        for model in MODELS:
            frame = metrics_by_model[model].loc[group_relevant_users]
            metric_values = {
                metric: frame[metric].to_numpy(dtype=float)
                for metric in METRICS
            }
            by_model_values[model] = metric_values
            row = {
                **group_context,
                "model": model,
                "metric_users": len(group_relevant_users),
                "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
                "seed": RANDOM_SEED,
            }
            _add_metric_columns(row, "", metric_values, samples)
            rows.append(row)

        hybrid = by_model_values["Hybrid"]
        hybrid_row = next(
            row for row in rows
            if row["activity_group"] == group and row["model"] == "Hybrid"
        )
        for comparator in ["MF", "CBF", "Popularity", "Item-kNN"]:
            for metric in METRICS:
                delta = hybrid[metric] - by_model_values[comparator][metric]
                mean, low, high = _bootstrap(delta, samples)
                column = metric.replace("@", "_at_").lower()
                prefix = comparator.lower().replace("-", "_")
                hybrid_row[f"hybrid_delta_{column}_vs_{prefix}"] = mean
                hybrid_row[f"hybrid_delta_{column}_vs_{prefix}_ci95_low"] = low
                hybrid_row[f"hybrid_delta_{column}_vs_{prefix}_ci95_high"] = high

    output = pd.DataFrame(rows)
    output.to_csv(OUTPUT_DIR / "track_a_context.csv", index=False)
    print(output.to_string(index=False))
    print(f"Saved {OUTPUT_DIR / 'track_a_context.csv'}")


if __name__ == "__main__":
    main()
