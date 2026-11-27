"""Run the frozen W13 evaluation; test mode is guarded by freeze-v1."""

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
METRICS = ("Recall@10", "NDCG@10", "HitRate@10")
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 42
EXPECTED_FINAL_TEST_PATHS_ERROR = (
    "Path file test belum diisi; isi di W13 setelah paket FinalTest dibuka."
)


class FinalEvalGuardError(RuntimeError):
    """Raised when a protected final-test precondition is not satisfied."""


def _git(repo_root, *args):
    return subprocess.check_output(
        ["git", *args],
        cwd=repo_root,
        text=True,
        stderr=subprocess.STDOUT,
    ).strip()


def require_confirmation(split, confirm):
    if split == "test" and not confirm:
        raise FinalEvalGuardError(
            "Final test requires --confirm-final-test."
        )


def require_test_paths(paths):
    required = ("interactions", "evaluable_users", "candidates")
    if any(paths.get(key) is None for key in required):
        raise FinalEvalGuardError(EXPECTED_FINAL_TEST_PATHS_ERROR)


def guard_freeze_tag(repo_root):
    try:
        _git(repo_root, "rev-parse", "--verify", "refs/tags/freeze-v1^{commit}")
    except subprocess.CalledProcessError as exc:
        raise FinalEvalGuardError(
            "Required tag freeze-v1 does not exist."
        ) from exc
    result = subprocess.run(
        ["git", "merge-base", "--is-ancestor", "freeze-v1", "HEAD"],
        cwd=repo_root,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise FinalEvalGuardError(
            "Tag freeze-v1 must be an ancestor of HEAD."
        )


def guard_only_new_pipeline_files(repo_root):
    output = _git(
        repo_root,
        "diff",
        "--name-status",
        "freeze-v1",
        "HEAD",
        "--",
        "src",
        "scripts",
    )
    changes = [line.split("\t", 1) for line in output.splitlines() if line]
    invalid = [entry for entry in changes if len(entry) != 2 or entry[0] != "A"]
    if invalid:
        raise FinalEvalGuardError(
            "Only newly added files (status A) are allowed under src/ and "
            f"scripts/ after freeze-v1; found: {invalid}"
        )


def guard_clean_worktree(repo_root):
    status = _git(
        repo_root,
        "status",
        "--porcelain",
        "--untracked-files=all",
    )
    if status:
        raise FinalEvalGuardError(
            "Final test requires a clean working tree:\n" + status
        )


def _newline_hashes(content):
    normalized_lf = content.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    normalized_crlf = normalized_lf.replace(b"\n", b"\r\n")
    return {
        "lf_sha256": hashlib.sha256(normalized_lf).hexdigest(),
        "crlf_sha256": hashlib.sha256(normalized_crlf).hexdigest(),
    }


def documented_freeze_hashes(manifest_path):
    pattern = re.compile(
        r"^\|\s*`([^`]+)`\s*\|\s*`([0-9a-f]{64})`\s*\|$",
        re.MULTILINE,
    )
    return {
        relative_path: digest
        for relative_path, digest in pattern.findall(
            manifest_path.read_text(encoding="utf-8")
        )
    }


def guard_frozen_hashes(repo_root, manifest_path, frozen_hashes):
    manifest_hashes = documented_freeze_hashes(manifest_path)
    for relative_path, expected in frozen_hashes.items():
        documented = manifest_hashes.get(relative_path)
        if documented is None:
            raise FinalEvalGuardError(
                f"Freeze manifest does not record SHA-256 for {relative_path}."
            )
        if documented != expected["documented_sha256"]:
            raise FinalEvalGuardError(
                f"Freeze manifest digest changed for {relative_path}."
            )
        if documented not in (expected["lf_sha256"], expected["crlf_sha256"]):
            raise FinalEvalGuardError(
                f"Recorded digest for {relative_path} is inconsistent with its "
                "LF/CRLF normalized checksums."
            )

        source = repo_root / relative_path
        if not source.is_file():
            raise FinalEvalGuardError(
                f"Required frozen input file is missing: {relative_path}"
            )
        actual = _newline_hashes(source.read_bytes())
        for line_ending in ("lf", "crlf"):
            field = f"{line_ending}_sha256"
            if actual[field] != expected[field]:
                raise FinalEvalGuardError(
                    f"Frozen input checksum mismatch for {relative_path} "
                    f"({line_ending.upper()} normalized)."
                )


def acquire_final_test_lock(repo_root):
    final_dir = repo_root / "results" / "final"
    lock_path = final_dir / ".lock"
    manifest_path = final_dir / "run_manifest.json"
    if lock_path.exists():
        raise FinalEvalGuardError(
            "Final-test lock already exists; a run has already started. "
            "Do not repeat unless the lock is manually removed."
        )
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise FinalEvalGuardError(
                "Existing final-test manifest cannot be verified; refusing a second run."
            ) from exc
        if manifest.get("status") == "complete":
            raise FinalEvalGuardError(
                "A completed final-test run already exists in results/final/."
            )

    final_dir.mkdir(parents=True, exist_ok=True)
    try:
        with lock_path.open("x", encoding="utf-8") as stream:
            json.dump(
                {
                    "status": "started",
                    "started_at_utc": datetime.now(timezone.utc).isoformat(),
                    "commit": _git(repo_root, "rev-parse", "HEAD"),
                    "tag": "freeze-v1",
                },
                stream,
                indent=2,
            )
            stream.write("\n")
    except FileExistsError as exc:
        raise FinalEvalGuardError(
            "Final-test lock already exists; refusing a second run."
        ) from exc
    return lock_path


def _load_config(repo_root):
    config_path = repo_root / "config" / "final_eval.py"
    spec = importlib.util.spec_from_file_location("final_eval_config", config_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load final evaluation config: {config_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_frozen_helpers(repo_root, output_dir):
    os.environ["RECOMMENDER_RESULTS_DIR"] = str(output_dir)
    source_dir = str(repo_root / "src")
    if source_dir not in sys.path:
        sys.path.insert(0, source_dir)

    from baseline_common import (  # noqa: PLC0415
        assert_no_seen_items,
        assert_same_candidates,
        assert_temporal_split,
        assert_top10_unique,
        assert_training_integrity,
        calculate_recall_ndcg_at_k,
        make_user_groups,
    )
    from config import (  # noqa: PLC0415
        EVAL_CONFIG,
        MF_CONFIG,
        POPULARITY_CONFIG,
        RANDOM_SEED,
        TFIDF_CONFIG,
    )
    from item_knn_baseline import (  # noqa: PLC0415
        build_binary_matrix,
        compute_item_norms,
        score_user,
    )
    from mf_variants import (  # noqa: PLC0415
        _fit_mf,
        _rank_popularity,
        _recommend_mf,
        _stable_top_k,
    )
    from pre_freeze_tuning import (  # noqa: PLC0415
        PROFILE_CONFIGS,
        VECTORIZER_CONFIGS,
        _fit_vectorizer,
        _history_maps,
        _profile_vector,
        _rank_cbf_config,
        _stable_rank,
        _text_documents,
    )

    return {
        "assert_no_seen_items": assert_no_seen_items,
        "assert_same_candidates": assert_same_candidates,
        "assert_temporal_split": assert_temporal_split,
        "assert_top10_unique": assert_top10_unique,
        "assert_training_integrity": assert_training_integrity,
        "calculate_recall_ndcg_at_k": calculate_recall_ndcg_at_k,
        "make_user_groups": make_user_groups,
        "EVAL_CONFIG": EVAL_CONFIG,
        "MF_CONFIG": MF_CONFIG,
        "POPULARITY_CONFIG": POPULARITY_CONFIG,
        "RANDOM_SEED": RANDOM_SEED,
        "TFIDF_CONFIG": TFIDF_CONFIG,
        "build_binary_matrix": build_binary_matrix,
        "compute_item_norms": compute_item_norms,
        "score_user": score_user,
        "_fit_mf": _fit_mf,
        "_rank_popularity": _rank_popularity,
        "_recommend_mf": _recommend_mf,
        "_stable_top_k": _stable_top_k,
        "PROFILE_CONFIGS": PROFILE_CONFIGS,
        "VECTORIZER_CONFIGS": VECTORIZER_CONFIGS,
        "_fit_vectorizer": _fit_vectorizer,
        "_history_maps": _history_maps,
        "_profile_vector": _profile_vector,
        "_rank_cbf_config": _rank_cbf_config,
        "_stable_rank": _stable_rank,
        "_text_documents": _text_documents,
    }


def _read_split_data(repo_root, config, split, helpers):
    from_paths = (
        config.VALIDATION_PATHS
        if split == "validation"
        else config.FINAL_TEST_PATHS
    )
    if split == "test":
        require_test_paths(from_paths)

    path_values = {
        "train": config.TRAINING_INTERACTIONS,
        "interactions": from_paths["interactions"],
        "evaluable_users": from_paths["evaluable_users"],
        "candidates": from_paths["candidates"],
        "activity": config.TRAIN_USER_ACTIVITY,
    }
    resolved = {
        name: (repo_root / relative).resolve()
        for name, relative in path_values.items()
    }
    missing = [str(path) for path in resolved.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Required evaluation input file(s) are missing: " + ", ".join(missing)
        )

    train = pd.read_csv(
        resolved["train"],
        dtype={"user_id": str, "item_id": str},
    )
    helpers["assert_training_integrity"](train)
    split_interactions = pd.read_csv(
        resolved["interactions"],
        dtype={"user_id": str, "item_id": str},
    )
    helpers["assert_temporal_split"](train, split_interactions)
    users = pd.read_csv(
        resolved["evaluable_users"],
        dtype={"user_id": str},
    )
    candidates = pd.read_csv(
        resolved["candidates"],
        dtype={"item_id": str},
    )
    helpers["assert_same_candidates"](candidates, candidates)
    activity = pd.read_csv(
        resolved["activity"],
        dtype={"user_id": str},
    )
    return train, split_interactions, users, candidates, activity


def _validate_frozen_selection(selection, helpers):
    if selection.get("seed") != 42 or helpers["RANDOM_SEED"] != 42:
        raise RuntimeError("Frozen random seed must be 42.")
    if selection.get("best_mf") != "ratings_row_l2_n32":
        raise RuntimeError("Frozen MF baseline must be ratings_row_l2_n32.")
    if selection.get("best_hybrid") != (
        "hybrid_mf_official_alpha_0p5_fusion_rrf_k60"
    ):
        raise RuntimeError("Unexpected frozen Hybrid configuration.")
    if selection.get("hybrid_component_mf_key") != "official":
        raise RuntimeError("Frozen Hybrid must use the official MF component.")
    if selection["hybrid_parameters"].get("fusion") != "rrf_k60":
        raise RuntimeError("Frozen Hybrid fusion must be RRF k=60.")
    if selection["hybrid_parameters"].get("rrf_k") != 60:
        raise RuntimeError("Frozen Hybrid RRF k must equal 60.")
    if selection["tfidf_parameters"].get("profile") != "rating_weighted_mean":
        raise RuntimeError("Frozen Hybrid/CBF profile must be rating-weighted mean.")
    if selection["mf_parameters"].get("n_iter") != helpers["MF_CONFIG"]["n_iter"]:
        raise RuntimeError("Selected MF iteration count differs from frozen code.")
    if (
        selection["tfidf_parameters"].get("max_features")
        != helpers["TFIDF_CONFIG"]["max_features"]
        or selection["tfidf_parameters"].get("min_df")
        != helpers["TFIDF_CONFIG"]["min_df"]
        or tuple(selection["tfidf_parameters"].get("ngram_range", ()))
        != tuple(helpers["TFIDF_CONFIG"]["ngram_range"])
        or selection["tfidf_parameters"].get("stop_words")
        != helpers["TFIDF_CONFIG"]["stop_words"]
    ):
        raise RuntimeError(
            "TF-IDF parameters in selected_configurations.json differ from frozen code."
        )


def _rank_item_knn(data, shrinkage, helpers):
    train, _, users, candidates, _ = data
    candidate_ids = sorted(candidates["item_id"].astype(str).tolist())
    helpers["assert_same_candidates"](candidate_ids, candidates["item_id"])
    positive_threshold = helpers["POPULARITY_CONFIG"]["positive_threshold"]
    matrix, user_to_idx, item_to_idx, _ = helpers["build_binary_matrix"](
        train,
        positive_threshold,
    )
    matrix_transposed = matrix.T.tocsr()
    norms = helpers["compute_item_norms"](matrix)
    scored_positions = np.asarray(
        [i for i, item_id in enumerate(candidate_ids) if item_id in item_to_idx],
        dtype=np.int32,
    )
    candidate_columns = np.asarray(
        [item_to_idx[candidate_ids[i]] for i in scored_positions],
        dtype=np.int32,
    )
    seen_by_user = (
        train.groupby("user_id")["item_id"]
        .apply(lambda values: set(values.astype(str)))
        .to_dict()
    )
    rankings = {}
    for user_id in users["user_id"].astype(str):
        scores = np.zeros(len(candidate_ids), dtype=np.float32)
        if user_id in user_to_idx:
            history = matrix[user_to_idx[user_id]].indices
            scores[scored_positions] = helpers["score_user"](
                history,
                matrix_transposed,
                norms,
                candidate_columns,
                shrinkage,
            )
        rankings[user_id] = helpers["_stable_top_k"](
            scores,
            candidate_ids,
            seen_by_user.get(user_id, set()),
        )
    return rankings, set(item_to_idx)


def _rank_frozen_hybrid(data, items, selection, helpers):
    train, _, users, candidates, _ = data
    candidate_ids = sorted(candidates["item_id"].astype(str).tolist())
    helpers["assert_same_candidates"](candidate_ids, candidates["item_id"])

    mf_parameters = selection["mf_parameters"]
    fitted = helpers["_fit_mf"](
        train,
        "ratings",
        int(mf_parameters["n_components"]),
    )
    _, _, _, user_to_idx, item_to_idx, user_factors, item_factors = fitted
    if set(candidate_ids) != set(item_to_idx):
        raise AssertionError("Hybrid MF component does not cover all warm candidates.")
    candidate_mf_factors = item_factors[
        np.asarray([item_to_idx[item_id] for item_id in candidate_ids], dtype=int)
    ]

    vector_parameters = selection["tfidf_parameters"]
    vector_config = {
        "id": selection["best_cbf"].replace("cbf_", ""),
        "max_features": vector_parameters["max_features"],
        "min_df": vector_parameters["min_df"],
        "ngram_range": tuple(vector_parameters["ngram_range"]),
    }
    items_matrix = helpers["_text_documents"](train)
    text_matrix = helpers["_fit_vectorizer"](items_matrix, vector_config)
    item_positions = {
        str(item_id): index
        for index, item_id in enumerate(items_matrix["item_id"])
    }
    candidate_text_matrix = text_matrix[
        np.asarray([item_positions[item_id] for item_id in candidate_ids], dtype=int)
    ]
    histories, seen_by_user = helpers["_history_maps"](train)
    profile_config = next(
        profile
        for profile in helpers["PROFILE_CONFIGS"]
        if profile["id"] == "rating_weighted_mean"
    )
    alpha = float(selection["hybrid_parameters"]["alpha"])
    rrf_k = int(selection["hybrid_parameters"]["rrf_k"])
    rankings = {}

    for user_id in users["user_id"].astype(str):
        seen = seen_by_user.get(user_id, set())
        user_index = user_to_idx.get(user_id)
        if user_index is None:
            mf_scores = np.zeros(len(candidate_ids), dtype=float)
        else:
            mf_scores = user_factors[user_index] @ candidate_mf_factors.T

        profile = helpers["_profile_vector"](
            text_matrix,
            item_positions,
            histories.get(user_id, []),
            profile_config,
        )
        if profile is None:
            cbf_scores = np.zeros(len(candidate_ids), dtype=float)
        else:
            cbf_scores = np.asarray(
                profile @ candidate_text_matrix.T
            ).ravel()

        mf_ranks = helpers["_stable_rank"](mf_scores, candidate_ids, seen)
        cbf_ranks = helpers["_stable_rank"](cbf_scores, candidate_ids, seen)
        fused = (
            alpha / (rrf_k + mf_ranks)
            + (1 - alpha) / (rrf_k + cbf_ranks)
        )
        rankings[user_id] = helpers["_stable_top_k"](
            fused,
            candidate_ids,
            seen,
        )
    return rankings


def _rank_all_models(data, selection, config_module, helpers):
    train = data[0]
    threshold = helpers["POPULARITY_CONFIG"]["positive_threshold"]
    items = pd.read_csv(
        ROOT / config_module.ITEM_METADATA,
        dtype={"item_id": str},
    )
    if items["item_id"].duplicated().any():
        raise AssertionError("items.csv contains duplicate item IDs.")

    popularity_rankings, _, _ = helpers["_rank_popularity"](data, threshold)
    mf_fit = helpers["_fit_mf"](
        train,
        "ratings_row_l2",
        int(selection["mf_parameters"]["n_components"]),
    )
    mf_rankings, _ = helpers["_recommend_mf"](data, mf_fit)

    knn_rankings, knn_item_ids = _rank_item_knn(
        data,
        int(selection["item_knn_parameters"]["shrinkage"]),
        helpers,
    )

    vector_parameters = selection["tfidf_parameters"]
    vector_config = {
        "id": selection["best_cbf"].replace("cbf_", ""),
        "max_features": vector_parameters["max_features"],
        "min_df": vector_parameters["min_df"],
        "ngram_range": tuple(vector_parameters["ngram_range"]),
    }
    profile_id = vector_parameters["profile"]
    profile_config = next(
        profile for profile in helpers["PROFILE_CONFIGS"]
        if profile["id"] == profile_id
    )
    train_items = helpers["_text_documents"](train)
    cbf_rankings = helpers["_rank_cbf_config"](
        data,
        train_items,
        vector_config,
        profile_config,
    )
    hybrid_rankings = _rank_frozen_hybrid(
        data,
        items,
        selection,
        helpers,
    )

    rankings = {
        "Popularity": popularity_rankings,
        "MF": mf_rankings,
        "Item-kNN": knn_rankings,
        "TF-IDF CBF": cbf_rankings,
        "Hybrid": hybrid_rankings,
    }
    for model_rankings in rankings.values():
        helpers["assert_same_candidates"](
            sorted(data[3]["item_id"].astype(str).tolist()),
            data[3]["item_id"],
        )
        helpers["assert_no_seen_items"](model_rankings, train)
        helpers["assert_top10_unique"](model_rankings)
    return rankings, knn_item_ids, items


def _activity_group_map(activity, helpers):
    grouped = helpers["make_user_groups"](activity.copy())
    grouped["user_id"] = grouped["user_id"].astype(str)
    return grouped.set_index("user_id")["activity_group"].astype(str).to_dict()


def _evaluate_model(rankings, data, helpers, group_map):
    train, split_interactions, users, candidates, _ = data
    threshold = helpers["EVAL_CONFIG"]["relevant_threshold"]
    k = helpers["EVAL_CONFIG"]["top_k"]
    evaluated_users = set(users["user_id"].astype(str))
    candidate_ids = set(candidates["item_id"].astype(str))
    seen = (
        train.groupby("user_id")["item_id"]
        .apply(lambda values: set(values.astype(str)))
        .to_dict()
    )
    targets = split_interactions[
        split_interactions["rating"].ge(threshold)
        & split_interactions["user_id"].astype(str).isin(evaluated_users)
        & split_interactions["item_id"].astype(str).isin(candidate_ids)
    ].copy()
    targets["user_id"] = targets["user_id"].astype(str)
    targets["item_id"] = targets["item_id"].astype(str)
    relevant = (
        targets.groupby("user_id")["item_id"]
        .apply(set)
        .to_dict()
    )

    rows = []
    user_ids = sorted(evaluated_users)
    for user_id in user_ids:
        relevant_items = relevant.get(user_id, set()) - seen.get(user_id, set())
        recommendations = []
        for item_id in rankings.get(user_id, []):
            item_id = str(item_id)
            if (
                item_id in candidate_ids
                and item_id not in seen.get(user_id, set())
                and item_id not in recommendations
            ):
                recommendations.append(item_id)
            if len(recommendations) == k:
                break

        if relevant_items:
            recall, ndcg = helpers["calculate_recall_ndcg_at_k"](
                recommendations,
                relevant_items,
                k=k,
            )
            hit_rate = float(any(item in relevant_items for item in recommendations))
        else:
            recall, ndcg, hit_rate = 0.0, 0.0, 0.0
        rows.append({
            "user_id": user_id,
            "activity_group": group_map.get(user_id, "Unknown"),
            "relevant_items": len(relevant_items),
            "Recall@10": recall,
            "NDCG@10": ndcg,
            "HitRate@10": hit_rate,
        })
    return pd.DataFrame(rows), relevant, seen


def _bootstrap_ci(values, seed=BOOTSTRAP_SEED):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(values), size=(BOOTSTRAP_RESAMPLES, len(values)))
    means = values[samples].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def _write_metrics(output_dir, per_user):
    per_user_path = output_dir / "per_user_metrics.csv"
    per_user.to_csv(per_user_path, index=False)
    included = per_user
    overall_rows = []
    for model, frame in included.groupby("model", sort=False):
        row = {"model": model, "users": int(frame["user_id"].nunique())}
        row.update({metric: float(frame[metric].mean()) for metric in METRICS})
        overall_rows.append(row)
    pd.DataFrame(overall_rows).to_csv(
        output_dir / "overall_metrics.csv",
        index=False,
    )

    group_rows = []
    for (model, group), frame in included.groupby(
        ["model", "activity_group"],
        sort=True,
    ):
        row = {
            "model": model,
            "activity_group": group,
            "users": int(frame["user_id"].nunique()),
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "seed": BOOTSTRAP_SEED,
        }
        for metric in METRICS:
            values = frame[metric].to_numpy(dtype=float)
            low, high = _bootstrap_ci(values)
            row[metric] = float(values.mean())
            row[f"{metric}_ci95_low"] = low
            row[f"{metric}_ci95_high"] = high
        group_rows.append(row)
    pd.DataFrame(group_rows).to_csv(
        output_dir / "group_metrics_ci.csv",
        index=False,
    )
    return included


def _write_paired_differences(output_dir, included):
    comparisons = (
        ("MF", "MF"),
        ("TF-IDF CBF", "CBF"),
        ("Popularity", "Popularity"),
        ("Item-kNN", "Item-kNN"),
    )
    rows = []
    groups = ["Overall", "Low", "Medium", "High"]
    for group in groups:
        group_data = included if group == "Overall" else included.loc[
            included["activity_group"].eq(group)
        ]
        for baseline, label in comparisons:
            hybrid = group_data.loc[
                group_data["model"].eq("Hybrid")
            ].set_index("user_id")
            other = group_data.loc[
                group_data["model"].eq(baseline)
            ].set_index("user_id")
            common = sorted(set(hybrid.index) & set(other.index))
            if not common:
                raise AssertionError(
                    f"No paired users for Hybrid versus {baseline} ({group})."
                )
            for metric in METRICS:
                delta = (
                    hybrid.loc[common, metric].to_numpy(dtype=float)
                    - other.loc[common, metric].to_numpy(dtype=float)
                )
                low, high = _bootstrap_ci(delta)
                rows.append({
                    "activity_group": group,
                    "comparison": f"Hybrid - {label}",
                    "metric": metric,
                    "users": len(common),
                    "delta": float(delta.mean()),
                    "ci95_low": low,
                    "ci95_high": high,
                    "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
                    "seed": BOOTSTRAP_SEED,
                })
    pd.DataFrame(rows).to_csv(
        output_dir / "paired_differences_ci.csv",
        index=False,
    )


def _write_coverage_and_errors(
    output_dir,
    data,
    per_user,
    relevant,
    seen,
    knn_item_ids,
    rankings,
    items,
    group_map,
):
    train, interactions, users, candidates, _ = data
    evaluable = set(users["user_id"].astype(str))
    train_users = set(train["user_id"].astype(str))
    train_items = set(train["item_id"].astype(str))
    candidate_ids = set(candidates["item_id"].astype(str))
    seen_by_user = seen
    threshold_rows = interactions["rating"].ge(4)
    positive = interactions.loc[threshold_rows].copy()
    positive["user_id"] = positive["user_id"].astype(str)
    positive["item_id"] = positive["item_id"].astype(str)

    reason_counts = {
        "below_relevance_threshold": int((~threshold_rows).sum()),
        "user_outside_training": 0,
        "user_not_evaluable": 0,
        "item_outside_training_or_candidate_universe": 0,
        "item_seen_in_training": 0,
        "eligible_relevant_interaction": 0,
    }
    for row in positive.itertuples(index=False):
        user_id, item_id = str(row.user_id), str(row.item_id)
        if user_id not in train_users:
            reason_counts["user_outside_training"] += 1
        elif user_id not in evaluable:
            reason_counts["user_not_evaluable"] += 1
        elif item_id not in train_items or item_id not in candidate_ids:
            reason_counts["item_outside_training_or_candidate_universe"] += 1
        elif item_id in seen_by_user.get(user_id, set()):
            reason_counts["item_seen_in_training"] += 1
        else:
            reason_counts["eligible_relevant_interaction"] += 1

    coverage_rows = [
        {
            "measure": "split_interactions",
            "count": len(interactions),
            "reason": "all rows in the selected split",
        },
        {
            "measure": "relevant_rating_ge_4",
            "count": len(positive),
            "reason": "selected relevance threshold",
        },
        {
            "measure": "evaluable_users",
            "count": len(evaluable),
            "reason": "configured split-specific evaluable user list",
        },
        {
            "measure": "warm_candidates",
            "count": len(candidate_ids),
            "reason": "shared warm candidate universe",
        },
    ]
    coverage_rows.extend(
        {
            "measure": "relevant_interactions_" + reason,
            "count": count,
            "reason": reason.replace("_", " "),
        }
        for reason, count in reason_counts.items()
    )
    pd.DataFrame(coverage_rows).to_csv(
        output_dir / "coverage.csv",
        index=False,
    )

    error_rows = []
    for group in ("Low", "Medium", "High"):
        group_users = sorted(
            user_id for user_id in evaluable
            if group_map.get(user_id) == group
        )
        for model in rankings:
            metrics = per_user.loc[
                per_user["model"].eq(model)
                & per_user["user_id"].isin(group_users)
            ]
            without_hit = int((metrics["HitRate@10"] == 0).sum())
            error_rows.append({
                "analysis": "users_without_hit",
                "activity_group": group,
                "model": model,
                "users": len(group_users),
                "count": without_hit,
                "proportion": without_hit / len(group_users) if group_users else 0.0,
            })

        missing_targets = {
            user_id: (
                relevant.get(user_id, set())
                - seen_by_user.get(user_id, set())
            ) & (candidate_ids - knn_item_ids)
            for user_id in group_users
        }
        users_with_missing = sum(bool(values) for values in missing_targets.values())
        missing_target_interactions = sum(len(values) for values in missing_targets.values())
        error_rows.append({
            "analysis": "item_knn_unreachable_targets",
            "activity_group": group,
            "model": "Item-kNN",
            "users": len(group_users),
            "count": users_with_missing,
            "proportion": (
                users_with_missing / len(group_users) if group_users else 0.0
            ),
            "target_interactions": missing_target_interactions,
        })
    pd.DataFrame(error_rows).to_csv(
        output_dir / "error_analysis.csv",
        index=False,
    )

    titles = (
        items.assign(item_id=items["item_id"].astype(str))
        .drop_duplicates("item_id")
        .set_index("item_id")["title"]
        .fillna("")
        .astype(str)
        .to_dict()
    )
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    train_interactions_by_user = train.groupby("user_id").size().to_dict()
    examples = []
    for group in ("Low", "Medium", "High"):
        members = sorted(
            user_id for user_id in evaluable
            if group_map.get(user_id) == group
        )
        selected_users = (
            sorted(rng.choice(members, size=min(5, len(members)), replace=False).tolist())
            if members else []
        )
        for user_id in selected_users:
            targets = relevant.get(user_id, set()) - seen_by_user.get(user_id, set())
            train_count = int(train_interactions_by_user.get(user_id, 0))
            for model, model_rankings in rankings.items():
                for rank, item_id in enumerate(model_rankings.get(user_id, [])[:10], 1):
                    examples.append({
                        "activity_group": group,
                        "user_id": user_id,
                        "train_interactions": train_count,
                        "model": model,
                        "rank": rank,
                        "item_id": item_id,
                        "title": titles.get(item_id, ""),
                        "hit": int(item_id in targets),
                    })
    pd.DataFrame(examples).to_csv(
        output_dir / "error_examples_top10.csv",
        index=False,
    )


def _compare_validation_to_cp2(output_dir, included, model_ids, repo_root):
    rows = []
    for model, baseline_key in model_ids.items():
        current = included.loc[included["model"].eq(model)].copy()
        baseline_path = (
            repo_root / "results" / "cp2" / f"{baseline_key}_user_metrics.csv"
        )
        baseline = pd.read_csv(baseline_path, dtype={"user_id": str})
        current = current.set_index("user_id").sort_index()
        baseline = baseline.set_index("user_id").sort_index()
        if not current.index.equals(baseline.index):
            raise AssertionError(
                f"{model}: final validation user population differs from CP2 "
                f"({len(current)} vs {len(baseline)})."
            )
        overall_path = (
            repo_root / "results" / "cp2" / f"{baseline_key}_overall_metrics.csv"
        )
        baseline_overall = pd.read_csv(overall_path).iloc[0]
        for metric in METRICS:
            per_user_delta = np.abs(
                current[metric].to_numpy(dtype=float)
                - baseline[metric].to_numpy(dtype=float)
            )
            overall_delta = abs(
                float(current[metric].mean())
                - float(baseline_overall[metric])
            )
            max_delta = float(per_user_delta.max()) if len(per_user_delta) else 0.0
            passed = max(max_delta, overall_delta) <= 1e-9
            rows.append({
                "model": model,
                "metric": metric,
                "max_abs_per_user_delta": max_delta,
                "overall_abs_delta": overall_delta,
                "status": "PASS" if passed else "FAIL",
            })
    report = pd.DataFrame(rows)
    report.to_csv(output_dir / "smoke_comparison.csv", index=False)
    if not report["status"].eq("PASS").all():
        raise AssertionError(
            "Validation smoke metrics differ from results/cp2 by more than 1e-9:\n"
            + report.loc[report["status"].eq("FAIL")].to_string(index=False)
        )
    print("Validation smoke comparison against results/cp2: all metrics PASS (<= 1e-9).")
    print(report.to_string(index=False))


def _write_manifest(output_dir, repo_root, split, input_hashes):
    output_hashes = {}
    for path in sorted(output_dir.rglob("*")):
        if path.is_file() and path.name not in {".lock", "run_manifest.json"}:
            output_hashes[path.relative_to(output_dir).as_posix()] = (
                hashlib.sha256(path.read_bytes()).hexdigest()
            )
    packages = {"Python": sys.version.split()[0]}
    for package in ("numpy", "pandas", "scipy", "scikit-learn"):
        packages[package] = importlib.metadata.version(package)
    manifest = {
        "status": "complete",
        "split": split,
        "commit": _git(repo_root, "rev-parse", "HEAD"),
        "tag": "freeze-v1",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": BOOTSTRAP_SEED,
        "packages": packages,
        "input_sha256": input_hashes,
        "outputs_sha256": output_hashes,
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _hash_input_files(repo_root, config, split):
    split_paths = (
        config.VALIDATION_PATHS
        if split == "validation"
        else config.FINAL_TEST_PATHS
    )
    values = {
        "training": config.TRAINING_INTERACTIONS,
        "split_interactions": split_paths["interactions"],
        "evaluable_users": split_paths["evaluable_users"],
        "candidates": split_paths["candidates"],
        "items": config.ITEM_METADATA,
    }
    hashes = {}
    for label, relative_path in values.items():
        content = (repo_root / relative_path).read_bytes()
        hashes[label] = _newline_hashes(content)
    return hashes


def run_evaluation(args):
    repo_root = ROOT
    config_module = _load_config(repo_root)
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = repo_root / output_dir
    output_dir = output_dir.resolve()
    final_dir = (repo_root / "results" / "final").resolve()

    lock_path = None
    if args.split == "test":
        require_confirmation(args.split, args.confirm_final_test)
        require_test_paths(config_module.FINAL_TEST_PATHS)
        if output_dir != final_dir:
            raise FinalEvalGuardError(
                "Test evaluation output must be results/final/."
            )
        guard_freeze_tag(repo_root)
        guard_only_new_pipeline_files(repo_root)
        guard_clean_worktree(repo_root)
        guard_frozen_hashes(
            repo_root,
            repo_root / "docs" / "FREEZE_CONFIG.md",
            config_module.FROZEN_INPUT_HASHES,
        )
        lock_path = acquire_final_test_lock(repo_root)
    else:
        require_confirmation(args.split, args.confirm_final_test)
        if output_dir == final_dir or final_dir in output_dir.parents:
            raise FinalEvalGuardError(
                "Validation smoke output must be outside results/final/."
            )
        if output_dir.exists() and any(output_dir.iterdir()):
            raise FileExistsError(
                f"Output directory is not empty: {output_dir}"
            )
        output_dir.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    helpers = _load_frozen_helpers(repo_root, output_dir)
    selection = json.loads(
        (repo_root / "results" / "cp2" / "selected_configurations.json")
        .read_text(encoding="utf-8")
    )
    _validate_frozen_selection(selection, helpers)
    data = _read_split_data(repo_root, config_module, args.split, helpers)
    group_map = _activity_group_map(data[4], helpers)
    rankings, knn_item_ids, items = _rank_all_models(
        data,
        selection,
        config_module,
        helpers,
    )

    model_ids = {
        "Popularity": "popularity",
        "MF": f"mf_variant_{selection['best_mf']}",
        "Item-kNN": "item_knn",
        "TF-IDF CBF": selection["best_cbf"],
        "Hybrid": selection["best_hybrid"],
    }
    user_frames = []
    relevant_by_model = {}
    seen = None
    for model, model_rankings in rankings.items():
        frame, relevant, seen = _evaluate_model(
            model_rankings,
            data,
            helpers,
            group_map,
        )
        frame.insert(0, "model", model)
        user_frames.append(frame)
        relevant_by_model[model] = relevant
    per_user = pd.concat(user_frames, ignore_index=True)
    included = _write_metrics(output_dir, per_user)
    _write_paired_differences(output_dir, included)
    _write_coverage_and_errors(
        output_dir,
        data,
        per_user,
        relevant_by_model["Popularity"],
        seen,
        knn_item_ids,
        rankings,
        items,
        group_map,
    )

    if args.split == "validation":
        _compare_validation_to_cp2(
            output_dir,
            included,
            model_ids,
            repo_root,
        )

    input_hashes = _hash_input_files(repo_root, config_module, args.split)
    _write_manifest(output_dir, repo_root, args.split, input_hashes)
    if lock_path is not None:
        lock_path.write_text(
            json.dumps(
                {
                    "status": "complete",
                    "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                    "commit": _git(repo_root, "rev-parse", "HEAD"),
                    "tag": "freeze-v1",
                },
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
    elapsed = time.perf_counter() - started
    print(f"Evaluation completed for split={args.split} in {elapsed:.2f}s.")
    print(f"Outputs: {output_dir}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--confirm-final-test", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        run_evaluation(args)
    except (FinalEvalGuardError, FileNotFoundError, FileExistsError) as exc:
        raise SystemExit(f"FINAL EVAL STOPPED: {exc}") from exc


if __name__ == "__main__":
    main()
