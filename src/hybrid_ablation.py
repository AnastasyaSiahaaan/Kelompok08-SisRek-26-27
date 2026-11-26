"""Run the predeclared 2x2 warm-validation Hybrid ablation."""

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = Path(
    os.environ.get("RECOMMENDER_RESULTS_DIR", ROOT / "results" / "cp2")
)
os.environ["RECOMMENDER_RESULTS_DIR"] = str(OUTPUT_DIR)

from baseline_common import (  # noqa: E402
    RESULT_DIR,
    assert_same_candidates,
    evaluate_rankings,
    load_data,
)
from config import MF_CONFIG, RANDOM_SEED  # noqa: E402
from mf_variants import (  # noqa: E402
    EXPECTED_CANDIDATES,
    EXPECTED_EVALUABLE_USERS,
    _append_tuning_log,
    _fit_mf,
)
from pre_freeze_tuning import (  # noqa: E402
    MF_VARIANTS,
    PROFILE_CONFIGS,
    VECTORIZER_CONFIGS,
    _history_maps,
    _fit_vectorizer,
    _normalise_minmax,
    _paired_bootstrap_delta,
    _profile_vector,
    _stable_rank,
    _stable_top_k,
    _text_documents,
    _validate_inputs,
)


ABLATIONS = [
    ("mean", "minmax", 0.5, None),
    ("mean", "rrf_k60", 0.5, 60),
    ("rating_weighted_mean", "minmax", 0.5, None),
    ("rating_weighted_mean", "rrf_k60", 0.5, 60),
]
EXPECTED_PRIOR_CONFIGURATIONS = 45


def _configuration_key(profile, fusion):
    return f"hybrid_ablation_profile_{profile}_fusion_{fusion}"


def _selected_vectorizer(selection):
    params = selection["tfidf_parameters"]
    for config in VECTORIZER_CONFIGS:
        if (
            config["max_features"] == params["max_features"]
            and config["min_df"] == params["min_df"]
            and list(config["ngram_range"]) == params["ngram_range"]
        ):
            return config
    raise ValueError("Selected TF-IDF vectorizer is not in the declared search space.")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = OUTPUT_DIR / "tuning_log.csv"
    if not log_path.is_file():
        raise FileNotFoundError("Run MF and pre-freeze tuning before the ablation.")
    existing_log = pd.read_csv(log_path)
    ablation_keys = {
        _configuration_key(profile, fusion)
        for profile, fusion, _, _ in ABLATIONS
    }
    logged_models = set(existing_log["model"].astype(str))
    if len(existing_log) not in {EXPECTED_PRIOR_CONFIGURATIONS, 49}:
        raise AssertionError(
            "Expected 45 prior validation configurations before adding the "
            f"ablation rows; found {len(existing_log)}."
        )
    if len(existing_log) == 49 and not ablation_keys.issubset(logged_models):
        raise AssertionError("The 49-row tuning log does not contain all ablation rows.")

    data = load_data()
    _validate_inputs(data)
    train, validation, users, candidates, activity = data
    candidate_ids = sorted(candidates["item_id"].astype(str).tolist())
    assert_same_candidates(candidate_ids, candidates["item_id"])

    selection_path = OUTPUT_DIR / "selected_configurations.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    mf_key = selection["hybrid_component_mf_key"]
    if mf_key == "official":
        mode = "ratings"
        n_components = MF_CONFIG["n_components"]
    elif mf_key.startswith("best_"):
        variant_name = mf_key[len("best_"):]
        try:
            mode, n_components = MF_VARIANTS[variant_name]
        except KeyError as exc:
            raise ValueError(f"Unknown selected Hybrid MF component: {mf_key}") from exc
    else:
        raise ValueError(f"Unknown selected Hybrid MF component: {mf_key}")
    fitted = _fit_mf(train, mode, n_components)
    _, _, _, user_to_idx, item_to_idx, user_factors, item_factors = fitted
    candidate_factors = item_factors[
        np.asarray([item_to_idx[item_id] for item_id in candidate_ids], dtype=int)
    ]

    items = _text_documents(train)
    vector_config = _selected_vectorizer(selection)
    item_matrix = _fit_vectorizer(items, vector_config)
    item_positions = {
        str(item_id): index for index, item_id in enumerate(items["item_id"])
    }
    candidate_matrix = item_matrix[
        np.asarray([item_positions[item_id] for item_id in candidate_ids], dtype=int)
    ]
    histories, seen_by_user = _history_maps(train)
    profile_configs = {
        config["id"]: config for config in PROFILE_CONFIGS
    }
    old_metrics_path = RESULT_DIR / "hybrid_old_reference_user_metrics.csv"
    if not old_metrics_path.is_file():
        raise FileNotFoundError(f"Missing old Hybrid comparison metrics: {old_metrics_path}")
    old_metrics = pd.read_csv(old_metrics_path, dtype={"user_id": str})
    if len(old_metrics) != EXPECTED_EVALUABLE_USERS:
        raise AssertionError("Old Hybrid metrics do not cover all evaluable users.")

    rows = []
    user_metrics_by_config = {}
    pending_logs = []
    for profile_name, fusion, alpha, rrf_k in ABLATIONS:
        model_key = _configuration_key(profile_name, fusion)
        if model_key in set(existing_log["model"].astype(str)):
            raise AssertionError(f"Ablation configuration already logged: {model_key}")
        profile_config = profile_configs[profile_name]
        rankings = {}
        started = time.perf_counter()
        for user_id in users["user_id"].astype(str):
            user_seen = seen_by_user.get(user_id, set())
            if user_id in user_to_idx:
                mf_scores = user_factors[user_to_idx[user_id]] @ candidate_factors.T
            else:
                mf_scores = np.zeros(len(candidate_ids), dtype=float)
            profile = _profile_vector(
                item_matrix,
                item_positions,
                histories.get(user_id, []),
                profile_config,
            )
            if profile is None:
                cbf_scores = np.zeros(len(candidate_ids), dtype=float)
            else:
                cbf_scores = np.asarray(profile @ candidate_matrix.T).ravel()

            if fusion == "minmax":
                fused_scores = (
                    alpha * _normalise_minmax(mf_scores)
                    + (1 - alpha) * _normalise_minmax(cbf_scores)
                )
            else:
                mf_ranks = _stable_rank(mf_scores, candidate_ids, user_seen)
                cbf_ranks = _stable_rank(cbf_scores, candidate_ids, user_seen)
                fused_scores = (
                    alpha / (rrf_k + mf_ranks)
                    + (1 - alpha) / (rrf_k + cbf_ranks)
                )
            rankings[user_id] = _stable_top_k(
                fused_scores,
                candidate_ids,
                user_seen,
            )

        parameters = {
            "mf_component": mf_key,
            "tfidf_vectorizer": vector_config["id"],
            "cbf_profile": profile_name,
            "fusion": fusion,
            "alpha": alpha,
            "rrf_k": rrf_k,
            "seed": RANDOM_SEED,
        }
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
                f"{model_key}: expected {EXPECTED_EVALUABLE_USERS} users, "
                f"got {len(user_metrics)}."
            )
        metrics = {
            metric: float(user_metrics[metric].mean())
            for metric in ("Recall@10", "NDCG@10")
        }
        pending_logs.append((model_key, parameters, metrics, time.perf_counter() - started))
        user_metrics_by_config[model_key] = user_metrics
        rows.append({
            "configuration": model_key,
            "cbf_profile": profile_name,
            "fusion": fusion,
            "alpha": alpha,
            "rrf_k": rrf_k,
            **metrics,
        })

    for model_key, parameters, metrics, elapsed in pending_logs:
        _append_tuning_log(model_key, parameters, metrics, elapsed)

    comparison_rows = []
    for row in rows:
        model_key = row["configuration"]
        confidence_intervals = _paired_bootstrap_delta(
            old_metrics,
            user_metrics_by_config[model_key],
            ["Recall@10", "NDCG@10"],
            samples=1_000,
            seed=RANDOM_SEED,
        )
        interval_by_metric = {
            interval["metric"]: interval for interval in confidence_intervals
        }
        comparison_rows.append({
            **row,
            "comparison": "hybrid_old_reference",
            "Recall@10_delta": interval_by_metric["Recall@10"]["new_minus_old"],
            "Recall@10_ci95_low": interval_by_metric["Recall@10"]["ci95_low"],
            "Recall@10_ci95_high": interval_by_metric["Recall@10"]["ci95_high"],
            "NDCG@10_delta": interval_by_metric["NDCG@10"]["new_minus_old"],
            "NDCG@10_ci95_low": interval_by_metric["NDCG@10"]["ci95_low"],
            "NDCG@10_ci95_high": interval_by_metric["NDCG@10"]["ci95_high"],
            "bootstrap_resamples": 1_000,
            "seed": RANDOM_SEED,
        })

    output = pd.DataFrame(comparison_rows)
    output.to_csv(OUTPUT_DIR / "hybrid_ablation.csv", index=False)
    log_after = pd.read_csv(log_path)
    if len(log_after) != 49:
        raise AssertionError(
            f"Expected 49 total validation configurations after ablation; "
            f"found {len(log_after)}."
        )
    print(output.to_string(index=False))
    print(f"Configurations recorded: {len(log_after)} (45 prior + 4 ablation)")
    print(f"Saved {OUTPUT_DIR / 'hybrid_ablation.csv'}")


if __name__ == "__main__":
    main()
