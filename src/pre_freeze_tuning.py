"""Warm-validation tuning for TF-IDF CBF and MF+CBF Hybrid."""

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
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
    load_data,
    load_items_train_only,
)
from config import (  # noqa: E402
    HYBRID_CONFIG,
    ITEM_KNN_CONFIG,
    MF_CONFIG,
    RANDOM_SEED,
    TFIDF_CONFIG,
)
from mf_variants import (  # noqa: E402
    EXPECTED_CANDIDATES,
    EXPECTED_EVALUABLE_USERS,
    _append_tuning_log,
    _evaluate,
    _fit_mf,
    _stable_top_k,
    _validate_inputs,
)


VECTORIZER_CONFIGS = [
    {
        "id": "vocab50_min2_uni",
        "max_features": 50_000,
        "min_df": 2,
        "ngram_range": (1, 1),
    },
    {
        "id": "vocab100_min2_bi",
        "max_features": 100_000,
        "min_df": 2,
        "ngram_range": (1, 2),
    },
    {
        "id": "vocab50_min5_bi",
        "max_features": 50_000,
        "min_df": 5,
        "ngram_range": (1, 2),
    },
    {
        "id": "vocab100_min5_uni",
        "max_features": 100_000,
        "min_df": 5,
        "ngram_range": (1, 1),
    },
]
PROFILE_CONFIGS = [
    {"id": "mean", "aggregation": "mean", "rating_weighted": False},
    {"id": "sum", "aggregation": "sum", "rating_weighted": False},
    {
        "id": "rating_weighted_mean",
        "aggregation": "mean",
        "rating_weighted": True,
    },
    {
        "id": "rating_weighted_sum",
        "aggregation": "sum",
        "rating_weighted": True,
    },
]
ALPHAS = [0.1, 0.3, 0.5, 0.7, 0.9]
RRF_K = 60
MF_VARIANTS = {
    "ratings_n16": ("ratings", 16),
    "ratings_n32": ("ratings", 32),
    "ratings_n64": ("ratings", 64),
    "ratings_n128": ("ratings", 128),
    "binary_positive_n32": ("binary_positive", 32),
    "low_ratings_zero_n32": ("low_ratings_zero", 32),
    "ratings_row_l2_n32": ("ratings_row_l2", 32),
}


def _text_documents(train):
    items = load_items_train_only(train)
    if len(items) != EXPECTED_CANDIDATES:
        raise AssertionError(
            f"Expected {EXPECTED_CANDIDATES} train-only metadata rows, got {len(items)}."
        )
    text_columns = [
        column
        for column in [
            "title",
            "main_category",
            "categories",
            "features",
            "description",
            "content_text_basic",
        ]
        if column in items.columns
    ]
    if not text_columns:
        raise ValueError("No item text columns were found.")
    items["combined_text"] = (
        items[text_columns]
        .fillna("")
        .astype(str)
        .agg(" ".join, axis=1)
    )
    return items


def _fit_vectorizer(items, config):
    vectorizer = TfidfVectorizer(
        max_features=config["max_features"],
        min_df=config["min_df"],
        ngram_range=tuple(config["ngram_range"]),
        stop_words=TFIDF_CONFIG["stop_words"],
        dtype=np.float32,
    )
    matrix = vectorizer.fit_transform(items["combined_text"])
    if matrix.shape[0] != EXPECTED_CANDIDATES:
        raise AssertionError(
            f"Expected {EXPECTED_CANDIDATES} fitted documents, got {matrix.shape[0]}."
        )
    return matrix


def _history_maps(train):
    positive = train.loc[train["rating"] >= 4]
    histories = {}
    for user_id, frame in positive.groupby("user_id", sort=False):
        histories[str(user_id)] = list(zip(
            frame["item_id"].astype(str),
            frame["rating"].astype(float),
        ))
    seen = (
        train.groupby("user_id")["item_id"]
        .apply(lambda values: set(values.astype(str)))
        .to_dict()
    )
    return histories, seen


def _profile_vector(item_matrix, item_positions, history, profile_config):
    positions = [item_positions[item_id] for item_id, _ in history if item_id in item_positions]
    if not positions:
        return None
    history_matrix = item_matrix[positions]
    weights = np.asarray(
        [rating for item_id, rating in history if item_id in item_positions],
        dtype=np.float64,
    )
    if profile_config["rating_weighted"]:
        if profile_config["aggregation"] == "mean":
            weights = weights / weights.sum()
        profile = history_matrix.T.dot(weights)
    elif profile_config["aggregation"] == "mean":
        profile = np.asarray(history_matrix.mean(axis=0)).ravel()
    else:
        profile = np.asarray(history_matrix.sum(axis=0)).ravel()
    profile = normalize(np.asarray(profile).reshape(1, -1))
    return profile


def _rank_cbf_config(data, items, vector_config, profile_config):
    train, _, users, candidates, _ = data
    item_matrix = _fit_vectorizer(items, vector_config)
    item_positions = {
        str(item_id): index for index, item_id in enumerate(items["item_id"])
    }
    candidate_ids = sorted(candidates["item_id"].astype(str).tolist())
    assert_same_candidates(candidate_ids, candidates["item_id"])
    candidate_matrix = item_matrix[
        np.asarray([item_positions[item_id] for item_id in candidate_ids], dtype=int)
    ]
    histories, seen = _history_maps(train)

    rankings = {}
    for user_id in users["user_id"].astype(str):
        profile = _profile_vector(
            item_matrix,
            item_positions,
            histories.get(user_id, []),
            profile_config,
        )
        if profile is None:
            rankings[user_id] = []
            continue
        scores = np.asarray(profile @ candidate_matrix.T).ravel()
        rankings[user_id] = _stable_top_k(
            scores,
            candidate_ids,
            seen.get(user_id, set()),
        )
    return rankings


def _normalise_minmax(scores):
    low = float(np.min(scores))
    high = float(np.max(scores))
    if high == low:
        return np.zeros_like(scores, dtype=float)
    return (scores - low) / (high - low)


def _stable_rank(scores, candidate_ids, seen_items):
    masked = np.asarray(scores, dtype=float).copy()
    for position, item_id in enumerate(candidate_ids):
        if item_id in seen_items:
            masked[position] = -np.inf
    order = np.lexsort((np.asarray(candidate_ids, dtype=object), -masked))
    ranks = np.empty(len(order), dtype=np.int32)
    ranks[order] = np.arange(1, len(order) + 1, dtype=np.int32)
    return ranks


def _variant_for_best(best_label):
    try:
        return MF_VARIANTS[best_label]
    except KeyError as exc:
        raise ValueError(f"Unknown selected MF variant: {best_label}") from exc


def _paired_bootstrap_delta(old, new, metrics, samples=1000, seed=42):
    merged = old.merge(new, on="user_id", suffixes=("_old", "_new"))
    if len(merged) != len(old) or len(merged) != len(new):
        raise AssertionError("Paired bootstrap requires identical user populations.")
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(merged), size=(samples, len(merged)))
    rows = []
    for metric in metrics:
        differences = (
            merged[f"{metric}_new"].to_numpy()
            - merged[f"{metric}_old"].to_numpy()
        )
        bootstrap_means = differences[sampled].mean(axis=1)
        rows.append({
            "metric": metric,
            "users": len(merged),
            "new_minus_old": float(differences.mean()),
            "ci95_low": float(np.percentile(bootstrap_means, 2.5)),
            "ci95_high": float(np.percentile(bootstrap_means, 97.5)),
            "bootstrap_resamples": samples,
            "seed": seed,
        })
    return rows


def _select_best(results):
    return sorted(
        results,
        key=lambda row: (
            -row["NDCG@10"],
            -row["Recall@10"],
            row["configuration"],
        ),
    )[0]


def _run_cbf_tuning(data, items):
    results = []
    old_key = "cbf_vocab100_min2_bi_mean"
    for vector_config in VECTORIZER_CONFIGS:
        for profile_config in PROFILE_CONFIGS:
            key = f"cbf_{vector_config['id']}_{profile_config['id']}"
            parameters = {
                "max_features": vector_config["max_features"],
                "min_df": vector_config["min_df"],
                "ngram_range": list(vector_config["ngram_range"]),
                "stop_words": TFIDF_CONFIG["stop_words"],
                "text_columns": [
                    "title",
                    "main_category",
                    "categories",
                    "features",
                    "description",
                    "content_text_basic",
                ],
                "profile": profile_config["id"],
                "seed": RANDOM_SEED,
            }
            started_at = time.perf_counter()
            rankings = _rank_cbf_config(
                data,
                items,
                vector_config,
                profile_config,
            )
            user_metrics, metrics = _evaluate(
                key,
                rankings,
                data,
                parameters,
                started_at,
            )
            results.append({
                "configuration": key,
                "vectorizer_id": vector_config["id"],
                "profile_id": profile_config["id"],
                "parameters": json.dumps(parameters, sort_keys=True),
                **metrics,
                "evaluated_users": len(user_metrics),
            })
            print(
                f"{key}: Recall@10={metrics['Recall@10']:.6f}, "
                f"NDCG@10={metrics['NDCG@10']:.6f}"
            )

    result_df = pd.DataFrame(results)
    result_df.to_csv(OUTPUT_DIR / "cbf_variant_results.csv", index=False)
    best = _select_best(results)
    return best, old_key, result_df


def _generate_hybrid_rankings(
    data,
    items,
    best_cbf,
    old_cbf,
    mf_models,
    old_mf_key,
    mf_fit_seconds,
):
    train, _, users, candidates, _ = data
    candidate_ids = sorted(candidates["item_id"].astype(str).tolist())
    assert_same_candidates(candidate_ids, candidates["item_id"])

    histories, seen = _history_maps(train)
    candidate_factors_by_mf = {}
    user_to_idx_by_mf = {}
    user_factors_by_mf = {}
    for key, fitted in mf_models.items():
        _, _, _, user_to_idx, item_to_idx, user_factors, item_factors = fitted
        if set(candidate_ids) != set(item_to_idx):
            raise AssertionError("MF candidate universe differs from warm candidates.")
        candidate_indices = np.asarray(
            [item_to_idx[item_id] for item_id in candidate_ids],
            dtype=int,
        )
        candidate_factors_by_mf[key] = item_factors[candidate_indices]
        user_to_idx_by_mf[key] = user_to_idx
        user_factors_by_mf[key] = user_factors

    cbf_specs = {best_cbf["configuration"]: best_cbf}
    if old_cbf["configuration"] not in cbf_specs:
        cbf_specs[old_cbf["configuration"]] = old_cbf
    cbf_scores_data = {}
    shared_fit_seconds = 0.0
    for configuration_key, result_row in cbf_specs.items():
        vector_config = next(
            config for config in VECTORIZER_CONFIGS
            if config["id"] == result_row["vectorizer_id"]
        )
        profile_config = next(
            config for config in PROFILE_CONFIGS
            if config["id"] == result_row["profile_id"]
        )
        fit_start = time.perf_counter()
        item_matrix = _fit_vectorizer(items, vector_config)
        shared_fit_seconds += time.perf_counter() - fit_start
        item_positions = {
            str(item_id): index for index, item_id in enumerate(items["item_id"])
        }
        candidate_matrix = item_matrix[
            np.asarray([item_positions[item_id] for item_id in candidate_ids], dtype=int)
        ]
        cbf_scores_data[configuration_key] = (
            item_matrix,
            item_positions,
            candidate_matrix,
            profile_config,
        )

    grid_keys = []
    for mf_key in mf_models:
        for alpha in ALPHAS:
            for fusion in ("minmax", "rrf_k60"):
                grid_keys.append({
                    "key": (
                        f"hybrid_mf_{mf_key}_alpha_{alpha:.1f}_"
                        f"fusion_{fusion}"
                    ).replace(".", "p"),
                    "mf_key": mf_key,
                    "alpha": alpha,
                    "fusion": fusion,
                    "cbf_key": best_cbf["configuration"],
                })

    old_grid_key = None
    for setting in grid_keys:
        if (
            setting["mf_key"] == old_mf_key
            and setting["cbf_key"] == old_cbf["configuration"]
            and setting["alpha"] == 0.5
            and setting["fusion"] == "minmax"
        ):
            old_grid_key = setting["key"]
            break
    if old_grid_key is None:
        grid_keys.append({
            "key": "hybrid_old_reference",
            "mf_key": old_mf_key,
            "alpha": HYBRID_CONFIG["alpha"],
            "fusion": HYBRID_CONFIG["normalization"],
            "cbf_key": old_cbf["configuration"],
            "is_reference": True,
        })
        old_grid_key = "hybrid_old_reference"

    rankings_by_key = {setting["key"]: {} for setting in grid_keys}
    ranking_seconds = {setting["key"]: 0.0 for setting in grid_keys}
    shared_score_seconds = 0.0
    for user_id in users["user_id"].astype(str):
        user_start = time.perf_counter()
        user_seen = seen.get(user_id, set())
        mf_scores = {}
        for mf_key in mf_models:
            factors = user_factors_by_mf[mf_key]
            user_index = user_to_idx_by_mf[mf_key].get(user_id)
            if user_index is None:
                mf_scores[mf_key] = np.zeros(len(candidate_ids), dtype=float)
            else:
                mf_scores[mf_key] = (
                    factors[user_index] @ candidate_factors_by_mf[mf_key].T
                )

        cbf_scores = {}
        for configuration_key, (
            item_matrix,
            item_positions,
            candidate_matrix,
            profile_config,
        ) in cbf_scores_data.items():
            profile = _profile_vector(
                item_matrix,
                item_positions,
                histories.get(user_id, []),
                profile_config,
            )
            if profile is None:
                cbf_scores[configuration_key] = np.zeros(
                    len(candidate_ids),
                    dtype=float,
                )
            else:
                cbf_scores[configuration_key] = np.asarray(
                    profile @ candidate_matrix.T
                ).ravel()

        mf_ranks = {}
        cbf_ranks = {}
        if any(setting["fusion"] == "rrf_k60" for setting in grid_keys):
            mf_ranks = {
                key: _stable_rank(values, candidate_ids, user_seen)
                for key, values in mf_scores.items()
            }
            cbf_ranks = {
                key: _stable_rank(values, candidate_ids, user_seen)
                for key, values in cbf_scores.items()
            }
        shared_score_seconds += time.perf_counter() - user_start
        for setting in grid_keys:
            setting_start = time.perf_counter()
            alpha = setting["alpha"]
            mf_values = mf_scores[setting["mf_key"]]
            cbf_values = cbf_scores[setting["cbf_key"]]
            if setting["fusion"] == "minmax":
                fused = (
                    alpha * _normalise_minmax(mf_values)
                    + (1 - alpha) * _normalise_minmax(cbf_values)
                )
            else:
                fused = (
                    alpha / (RRF_K + mf_ranks[setting["mf_key"]])
                    + (1 - alpha) / (RRF_K + cbf_ranks[setting["cbf_key"]])
                )
            rankings_by_key[setting["key"]][user_id] = _stable_top_k(
                fused,
                candidate_ids,
                user_seen,
            )
            ranking_seconds[setting["key"]] += time.perf_counter() - setting_start

    # Share the one-time model/score generation cost evenly across tested rows.
    amortized_shared_seconds = (
        mf_fit_seconds + shared_fit_seconds + shared_score_seconds
    ) / max(1, len(grid_keys))
    results = []
    for setting in grid_keys:
        model_key = setting["key"]
        parameters = {
            "mf_component": setting["mf_key"],
            "cbf_component": setting["cbf_key"],
            "alpha": setting["alpha"],
            "fusion": setting["fusion"],
            "rrf_k": RRF_K if setting["fusion"] == "rrf_k60" else None,
            "seed": RANDOM_SEED,
            "timing_note": "shared scoring cost amortized over this sweep",
        }
        evaluate_start = time.perf_counter()
        user_metrics, metrics = _evaluate(
            model_key,
            rankings_by_key[model_key],
            data,
            parameters,
            time.perf_counter()
            - (
                ranking_seconds[model_key]
                + amortized_shared_seconds
            ),
        )
        # _evaluate measures from its received start time; adjust the logged
        # runtime to the exact per-row ranking/evaluation plus shared allocation.
        elapsed_for_row = (
            ranking_seconds[model_key]
            + amortized_shared_seconds
            + time.perf_counter()
            - evaluate_start
        )
        _rewrite_last_log_time(model_key, elapsed_for_row)
        result_row = {
            "configuration": model_key,
            "mf_component": setting["mf_key"],
            "cbf_component": setting["cbf_key"],
            "alpha": setting["alpha"],
            "fusion": setting["fusion"],
            "Recall@10": metrics["Recall@10"],
            "NDCG@10": metrics["NDCG@10"],
            "evaluated_users": len(user_metrics),
            "is_old_reference": model_key == old_grid_key,
        }
        results.append(result_row)
        print(
            f"{model_key}: Recall@10={metrics['Recall@10']:.6f}, "
            f"NDCG@10={metrics['NDCG@10']:.6f}"
        )
        del rankings_by_key[model_key]

    return results, old_grid_key


def _rewrite_last_log_time(model_key, elapsed_seconds):
    path = OUTPUT_DIR / "tuning_log.csv"
    log = pd.read_csv(path)
    matching = log.index[log["model"] == model_key]
    if len(matching) == 0:
        raise AssertionError(f"Missing tuning log row for {model_key}.")
    log.loc[matching[-1], "time_seconds"] = elapsed_seconds
    log.to_csv(path, index=False)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_data()
    _validate_inputs(data)
    train, _, _, candidates, _ = data
    train = train.copy()
    train["user_id"] = train["user_id"].astype(str)
    train["item_id"] = train["item_id"].astype(str)
    data = (train,) + data[1:]
    if len(candidates) != EXPECTED_CANDIDATES:
        raise AssertionError("Unexpected warm candidate count.")
    items = _text_documents(train)

    best_cbf, old_cbf_key, cbf_results = _run_cbf_tuning(data, items)
    old_cbf_row = cbf_results.loc[
        cbf_results["configuration"] == old_cbf_key
    ].iloc[0].to_dict()
    old_cbf_row["configuration"] = old_cbf_key

    mf_result_path = OUTPUT_DIR / "mf_variant_results.csv"
    if not mf_result_path.exists():
        raise FileNotFoundError(
            "Run python src/mf_variants.py before CBF/Hybrid tuning."
        )
    mf_results = pd.read_csv(mf_result_path)
    best_mf = mf_results.sort_values(
        ["NDCG@10", "Recall@10", "configuration"],
        ascending=[False, False, True],
    ).iloc[0]
    best_mf_label = str(best_mf["configuration"])
    best_mode, best_components = _variant_for_best(best_mf_label)

    mf_fit_start = time.perf_counter()
    mf_models = {}
    for label, mode, components in [
        ("official", "ratings", MF_CONFIG["n_components"]),
        (f"best_{best_mf_label}", best_mode, best_components),
    ]:
        if label == "best_ratings_n32" and "official" in mf_models:
            continue
        if label == "official" and best_mf_label == "ratings_n32":
            mf_models[label] = _fit_mf(train, mode, components)
        elif label.startswith("best_") and best_mf_label == "ratings_n32":
            continue
        else:
            mf_models[label] = _fit_mf(train, mode, components)

    old_mf_key = "official"
    if best_mf_label == "ratings_n32":
        best_component_key = "official"
    else:
        best_component_key = f"best_{best_mf_label}"
    if best_component_key not in mf_models:
        raise AssertionError("Selected MF component was not fitted.")
    mf_fit_seconds = time.perf_counter() - mf_fit_start

    grid_results, old_hybrid_key = _generate_hybrid_rankings(
        data,
        items,
        best_cbf,
        old_cbf_row,
        mf_models,
        old_mf_key,
        mf_fit_seconds,
    )
    hybrid_results = pd.DataFrame(grid_results)
    hybrid_results.to_csv(OUTPUT_DIR / "hybrid_variant_results.csv", index=False)
    best_hybrid = _select_best(grid_results)

    cbf_best_metrics = pd.read_csv(
        RESULT_DIR / f"{best_cbf['configuration']}_user_metrics.csv",
        dtype={"user_id": str},
    )
    cbf_old_metrics = pd.read_csv(
        RESULT_DIR / f"{old_cbf_key}_user_metrics.csv",
        dtype={"user_id": str},
    )
    hybrid_best_metrics = pd.read_csv(
        RESULT_DIR / f"{best_hybrid['configuration']}_user_metrics.csv",
        dtype={"user_id": str},
    )
    hybrid_old_metrics = pd.read_csv(
        RESULT_DIR / f"{old_hybrid_key}_user_metrics.csv",
        dtype={"user_id": str},
    )
    mf_best_metrics = pd.read_csv(
        RESULT_DIR / f"mf_variant_{best_mf_label}_user_metrics.csv",
        dtype={"user_id": str},
    )
    mf_old_metrics = pd.read_csv(
        RESULT_DIR / "mf_variant_ratings_n32_user_metrics.csv",
        dtype={"user_id": str},
    )
    if any(
        len(frame) != EXPECTED_EVALUABLE_USERS
        for frame in [
            cbf_best_metrics,
            cbf_old_metrics,
            hybrid_best_metrics,
            hybrid_old_metrics,
            mf_best_metrics,
            mf_old_metrics,
        ]
    ):
        raise AssertionError("Bootstrap inputs do not contain all evaluable users.")

    comparisons = []
    for model_name, old_metrics, best_metrics, old_key, best_key in [
        (
            "MF",
            mf_old_metrics,
            mf_best_metrics,
            "ratings_n32",
            best_mf_label,
        ),
        (
            "TF-IDF CBF",
            cbf_old_metrics,
            cbf_best_metrics,
            old_cbf_key,
            best_cbf["configuration"],
        ),
        (
            "Hybrid",
            hybrid_old_metrics,
            hybrid_best_metrics,
            old_hybrid_key,
            best_hybrid["configuration"],
        ),
    ]:
        for row in _paired_bootstrap_delta(
            old_metrics,
            best_metrics,
            ["Recall@10", "NDCG@10"],
            samples=1000,
            seed=RANDOM_SEED,
        ):
            comparisons.append({
                "model": model_name,
                "old_configuration": old_key,
                "best_configuration": best_key,
                **row,
            })
    pd.DataFrame(comparisons).to_csv(
        OUTPUT_DIR / "pre_freeze_paired_bootstrap_ci.csv",
        index=False,
    )

    selection = {
        "seed": RANDOM_SEED,
        "selection_metric": "NDCG@10, then Recall@10, then configuration name",
        "best_mf": best_mf_label,
        "best_cbf": best_cbf["configuration"],
        "old_cbf": old_cbf_key,
        "best_hybrid": best_hybrid["configuration"],
        "old_hybrid": old_hybrid_key,
        "candidate_count": len(candidates),
        "evaluable_users": len(data[2]),
        "validation_protocol": "warm; rating>=4; remove training-seen items",
        "hybrid_component_mf_key": best_hybrid["mf_component"],
        "mf_parameters": {
            "configuration": best_mf_label,
            "representation": str(best_mf["representation"]),
            "n_components": int(best_mf["n_components"]),
            "n_iter": MF_CONFIG["n_iter"],
            "random_state": RANDOM_SEED,
        },
        "tfidf_parameters": json.loads(best_cbf["parameters"]),
        "hybrid_parameters": {
            "configuration": best_hybrid["configuration"],
            "mf_component": best_hybrid["mf_component"],
            "cbf_component": best_hybrid["cbf_component"],
            "alpha": float(best_hybrid["alpha"]),
            "fusion": best_hybrid["fusion"],
            "rrf_k": RRF_K if best_hybrid["fusion"] == "rrf_k60" else None,
        },
        "item_knn_parameters": dict(ITEM_KNN_CONFIG),
    }
    (OUTPUT_DIR / "selected_configurations.json").write_text(
        json.dumps(selection, indent=2),
        encoding="utf-8",
    )
    print("Selected configurations:")
    print(json.dumps(selection, indent=2))


if __name__ == "__main__":
    main()
