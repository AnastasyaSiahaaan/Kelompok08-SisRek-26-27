"""Validation-only diagnosis and variants for the official MF baseline."""

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize


BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = Path(
    os.environ.get(
        "RECOMMENDER_RESULTS_DIR",
        BASE_DIR / "results" / "pre_freeze",
    )
)
os.environ["RECOMMENDER_RESULTS_DIR"] = str(OUTPUT_DIR)

from baseline_common import (  # noqa: E402
    RESULT_DIR,
    assert_same_candidates,
    assert_training_integrity,
    evaluate_rankings,
    load_data,
    make_user_groups,
)
from config import MF_CONFIG, RANDOM_SEED  # noqa: E402


EXPECTED_EVALUABLE_USERS = 11_659
EXPECTED_CANDIDATES = 22_753
LOG_COLUMNS = [
    "model",
    "parameter",
    "Recall@10",
    "NDCG@10",
    "time_seconds",
]


def _append_tuning_log(model_name, parameters, metrics, elapsed_seconds):
    path = OUTPUT_DIR / "tuning_log.csv"
    row = pd.DataFrame([{
        "model": model_name,
        "parameter": json.dumps(parameters, sort_keys=True),
        "Recall@10": metrics["Recall@10"],
        "NDCG@10": metrics["NDCG@10"],
        "time_seconds": elapsed_seconds,
    }], columns=LOG_COLUMNS)
    if path.exists():
        existing = pd.read_csv(path)
        parameter = row.loc[0, "parameter"]
        existing = existing.loc[
            ~(
                existing["model"].eq(model_name)
                & existing["parameter"].eq(parameter)
            )
        ]
        row = pd.concat([existing, row], ignore_index=True)
    row.to_csv(path, index=False)


def _build_matrix(train, mode):
    user_ids = train["user_id"].drop_duplicates().tolist()
    item_ids = train["item_id"].drop_duplicates().tolist()
    user_to_idx = {user_id: index for index, user_id in enumerate(user_ids)}
    item_to_idx = {item_id: index for index, item_id in enumerate(item_ids)}

    pairs = (
        train.groupby(["user_id", "item_id"], as_index=False)["rating"]
        .mean()
    )
    if mode == "ratings":
        values = pairs["rating"].astype(float).to_numpy()
    elif mode == "binary_positive":
        positive_pairs = (
            train.loc[train["rating"] >= 4]
            .groupby(["user_id", "item_id"], as_index=False)
            .size()
        )
        pairs = positive_pairs[["user_id", "item_id"]]
        values = np.ones(len(pairs), dtype=float)
    elif mode == "low_ratings_zero":
        values = pairs["rating"].where(pairs["rating"] >= 4, 0).astype(float).to_numpy()
    else:
        raise ValueError(f"Unknown matrix mode: {mode}")

    matrix = coo_matrix(
        (
            values,
            (
                pairs["user_id"].map(user_to_idx).to_numpy(),
                pairs["item_id"].map(item_to_idx).to_numpy(),
            ),
        ),
        shape=(len(user_ids), len(item_ids)),
    ).tocsr()
    matrix.eliminate_zeros()

    return matrix, user_ids, item_ids, user_to_idx, item_to_idx


def _stable_top_k(scores, candidate_ids, seen_items, k=10):
    eligible = np.asarray(
        [item_id not in seen_items for item_id in candidate_ids],
        dtype=bool,
    )
    valid_positions = np.flatnonzero(eligible & np.isfinite(scores))
    if len(valid_positions) == 0:
        return []

    k = min(k, len(valid_positions))
    valid_scores = scores[valid_positions]
    threshold = np.partition(valid_scores, len(valid_scores) - k)[
        len(valid_scores) - k
    ]
    better = valid_positions[valid_scores > threshold]
    tied = valid_positions[valid_scores == threshold]
    tied = sorted(tied, key=lambda position: candidate_ids[position])
    selected = list(better) + tied[: k - len(better)]
    selected.sort(
        key=lambda position: (
            -float(scores[position]),
            candidate_ids[position],
        )
    )
    return [candidate_ids[position] for position in selected]


def _evaluate(model_key, rankings, data, parameters, started_at):
    train, validation, users, candidates, activity = data
    evaluate_rankings(
        model_key,
        rankings,
        train,
        validation,
        users,
        candidates,
        activity,
    )
    user_metrics = pd.read_csv(
        RESULT_DIR / f"{model_key}_user_metrics.csv",
        dtype={"user_id": str},
    )
    if len(user_metrics) != EXPECTED_EVALUABLE_USERS:
        raise AssertionError(
            f"{model_key}: expected {EXPECTED_EVALUABLE_USERS} evaluated users, "
            f"got {len(user_metrics)}."
        )
    metrics = {
        "Recall@10": float(user_metrics["Recall@10"].mean()),
        "NDCG@10": float(user_metrics["NDCG@10"].mean()),
    }
    _append_tuning_log(
        model_key,
        parameters,
        metrics,
        time.perf_counter() - started_at,
    )
    return user_metrics, metrics


def _rank_popularity(data, positive_threshold):
    train, _, users, candidates, _ = data
    positive = train.loc[train["rating"] >= positive_threshold]
    counts = positive.groupby("item_id").size().to_dict()
    candidate_ids = sorted(candidates["item_id"].astype(str).tolist())
    assert_same_candidates(candidate_ids, candidates["item_id"])
    ordered = sorted(candidate_ids, key=lambda item: (-counts.get(item, 0), item))
    seen = train.groupby("user_id")["item_id"].apply(set).to_dict()
    rankings = {
        str(user_id): [item for item in ordered if item not in seen.get(str(user_id), set())][:10]
        for user_id in users["user_id"].astype(str)
    }
    return rankings, counts, candidate_ids


def _fit_mf(train, mode, n_components):
    fit_mode = "ratings" if mode == "ratings_row_l2" else mode
    matrix, user_ids, item_ids, user_to_idx, item_to_idx = _build_matrix(train, fit_mode)
    if mode == "ratings_row_l2":
        matrix = normalize(matrix, norm="l2", axis=1, copy=True)

    actual_n = min(n_components, min(matrix.shape) - 1)
    if actual_n < 2:
        raise ValueError(f"Not enough dimensions for n_components={n_components}.")
    model = TruncatedSVD(
        n_components=actual_n,
        n_iter=MF_CONFIG["n_iter"],
        random_state=RANDOM_SEED,
    )
    user_factors = model.fit_transform(matrix)
    item_factors = model.components_.T
    return (
        matrix,
        user_ids,
        item_ids,
        user_to_idx,
        item_to_idx,
        user_factors,
        item_factors,
    )


def _recommend_mf(data, fitted):
    train, _, users, candidates, _ = data
    _, _, _, user_to_idx, item_to_idx, user_factors, item_factors = fitted
    candidate_ids = sorted(candidates["item_id"].astype(str).tolist())
    assert_same_candidates(candidate_ids, candidates["item_id"])
    candidate_indices = np.asarray(
        [item_to_idx[item_id] for item_id in candidate_ids],
        dtype=int,
    )
    candidate_factors = item_factors[candidate_indices]
    seen = (
        train.groupby("user_id")["item_id"]
        .apply(lambda values: set(values.astype(str)))
        .to_dict()
    )
    rankings = {}
    for user_id in users["user_id"].astype(str):
        if user_id not in user_to_idx:
            rankings[user_id] = []
            continue
        scores = user_factors[user_to_idx[user_id]] @ candidate_factors.T
        rankings[user_id] = _stable_top_k(
            scores,
            candidate_ids,
            seen.get(user_id, set()),
        )
    return rankings, candidate_ids


def _pairwise_overlap(rankings, popularity_rankings, activity):
    group_map = (
        make_user_groups(activity)
        .set_index("user_id")["activity_group"]
        .astype(str)
        .to_dict()
    )
    rows = []
    for user_id, items in rankings.items():
        pop_items = popularity_rankings.get(user_id, [])
        rows.append({
            "user_id": user_id,
            "activity_group": group_map.get(user_id, "Unknown"),
            "overlap_count": len(set(items[:10]) & set(pop_items[:10])),
            "overlap_fraction": len(set(items[:10]) & set(pop_items[:10])) / 10.0,
        })
    overlap = pd.DataFrame(rows)
    by_group = overlap.groupby("activity_group")["overlap_fraction"].mean().to_dict()
    return float(overlap["overlap_fraction"].mean()), by_group


def _validate_inputs(data):
    train, _, users, candidates, _ = data
    assert_training_integrity(train)
    if len(users) != EXPECTED_EVALUABLE_USERS:
        raise AssertionError(
            f"Expected {EXPECTED_EVALUABLE_USERS} evaluable users, got {len(users)}."
        )
    candidate_ids = set(candidates["item_id"].astype(str))
    if len(candidate_ids) != EXPECTED_CANDIDATES:
        raise AssertionError(
            f"Expected {EXPECTED_CANDIDATES} warm candidates, got {len(candidate_ids)}."
        )
    if candidate_ids != set(train["item_id"].astype(str)):
        raise AssertionError("Warm candidates do not match training item IDs.")
    assert_same_candidates(candidate_ids, candidates["item_id"])


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_data()
    _validate_inputs(data)
    train, _, _, candidates, activity = data
    train = train.copy()
    train["user_id"] = train["user_id"].astype(str)
    train["item_id"] = train["item_id"].astype(str)
    data = (train,) + data[1:]

    start = time.perf_counter()
    popularity_rankings, popularity_counts, candidate_ids = _rank_popularity(
        data,
        positive_threshold=4,
    )
    popularity_metrics, popularity_summary = _evaluate(
        "pre_popularity_reference",
        popularity_rankings,
        data,
        {"positive_threshold": 4, "candidate_count": len(candidate_ids)},
        start,
    )
    _ = popularity_metrics

    groups = make_user_groups(activity).set_index("user_id")["activity_group"].astype(str)
    variant_specs = [
        ("ratings_n32", "ratings", 32, "mean rating per observed pair; all ratings"),
        ("ratings_n16", "ratings", 16, "mean rating per observed pair; all ratings"),
        ("ratings_n64", "ratings", 64, "mean rating per observed pair; all ratings"),
        ("ratings_n128", "ratings", 128, "mean rating per observed pair; all ratings"),
        ("binary_positive_n32", "binary_positive", 32, "1 for rating >= 4 only"),
        ("low_ratings_zero_n32", "low_ratings_zero", 32, "ratings < 4 set to zero"),
        ("ratings_row_l2_n32", "ratings_row_l2", 32, "full ratings; user rows L2 normalized"),
    ]
    results = []
    audit_rows = []
    baseline_fitted = None

    for label, mode, components, representation in variant_specs:
        run_start = time.perf_counter()
        fitted = _fit_mf(train, mode, components)
        matrix = fitted[0]
        rankings, _ = _recommend_mf(data, fitted)
        user_metrics, metrics = _evaluate(
            f"mf_variant_{label}",
            rankings,
            data,
            {
                "matrix": representation,
                "n_components": components,
                "n_iter": MF_CONFIG["n_iter"],
                "random_state": RANDOM_SEED,
                "positive_threshold": 4,
                "seed": RANDOM_SEED,
            },
            run_start,
        )
        overlap, group_overlap = _pairwise_overlap(
            rankings,
            popularity_rankings,
            activity,
        )
        row = {
            "configuration": label,
            "representation": representation,
            "n_components": components,
            "Recall@10": metrics["Recall@10"],
            "NDCG@10": metrics["NDCG@10"],
            "overlap_with_popularity@10": overlap,
            "unique_items_recommended": len({
                item for values in rankings.values() for item in values[:10]
            }),
            "Low_overlap@10": group_overlap.get("Low"),
            "Medium_overlap@10": group_overlap.get("Medium"),
            "High_overlap@10": group_overlap.get("High"),
        }
        results.append(row)
        audit_rows.append({
            "configuration": label,
            "matrix_rows_users": matrix.shape[0],
            "matrix_columns_items": matrix.shape[1],
            "matrix_nonzero_cells": matrix.nnz,
            "training_rows": len(train),
            "training_users": train["user_id"].nunique(),
            "training_items": train["item_id"].nunique(),
            "training_rows_rating_below_4": int((train["rating"] < 4).sum()),
            "training_rows_rating_at_least_4": int((train["rating"] >= 4).sum()),
        })
        if label == "ratings_n32":
            baseline_fitted = fitted

        print(
            f"{label}: Recall@10={metrics['Recall@10']:.6f}, "
            f"NDCG@10={metrics['NDCG@10']:.6f}, "
            f"overlap@10={overlap:.6f}"
        )

    result_df = pd.DataFrame(results)
    result_df.to_csv(OUTPUT_DIR / "mf_variant_results.csv", index=False)
    pd.DataFrame(audit_rows).to_csv(OUTPUT_DIR / "mf_input_audit.csv", index=False)

    # Aggregate mean MF score over evaluable users without materializing the
    # full user-by-item score matrix.
    if baseline_fitted is None:
        raise AssertionError("Official MF reference was not fitted.")
    _, _, _, user_to_idx, item_to_idx, user_factors, item_factors = baseline_fitted
    evaluated_user_ids = data[2]["user_id"].astype(str).tolist()
    evaluated_indices = [user_to_idx[user_id] for user_id in evaluated_user_ids]
    mean_user_factor = user_factors[evaluated_indices].mean(axis=0)
    item_mean_scores = mean_user_factor @ item_factors.T
    train_positive_counts = (
        train.loc[train["rating"] >= 4].groupby("item_id").size().to_dict()
    )
    item_popularity = np.asarray(
        [train_positive_counts.get(item_id, 0) for item_id in candidate_ids],
        dtype=float,
    )
    item_scores = np.asarray(
        [item_mean_scores[item_to_idx[item_id]] for item_id in candidate_ids],
        dtype=float,
    )
    correlations = pd.DataFrame([{
        "item_count": len(candidate_ids),
        "score_definition": "mean predicted MF score over evaluable users",
        "popularity_definition": "positive training interactions (rating >= 4)",
        "pearson_score_vs_positive_count": float(pearsonr(item_scores, item_popularity).statistic),
        "spearman_score_vs_positive_count": float(spearmanr(item_scores, item_popularity).statistic),
        "pearson_score_vs_log1p_positive_count": float(
            pearsonr(item_scores, np.log1p(item_popularity)).statistic
        ),
        "spearman_score_vs_log1p_positive_count": float(
            spearmanr(item_scores, np.log1p(item_popularity)).statistic
        ),
    }])
    correlations.to_csv(OUTPUT_DIR / "mf_popularity_correlation.csv", index=False)

    sorted_results = result_df.sort_values(
        ["NDCG@10", "Recall@10", "configuration"],
        ascending=[False, False, True],
    )
    best = sorted_results.iloc[0]
    summary = pd.DataFrame([{
        "reference": "Popularity",
        "Recall@10": popularity_summary["Recall@10"],
        "NDCG@10": popularity_summary["NDCG@10"],
        "unique_items_recommended": len({
            item for values in popularity_rankings.values() for item in values[:10]
        }),
    }, {
        "reference": "best MF variant",
        "configuration": best["configuration"],
        "Recall@10": best["Recall@10"],
        "NDCG@10": best["NDCG@10"],
        "unique_items_recommended": best["unique_items_recommended"],
    }])
    summary.to_csv(OUTPUT_DIR / "mf_coverage_summary.csv", index=False)
    print(f"Best MF by NDCG@10: {best['configuration']}")


if __name__ == "__main__":
    main()
