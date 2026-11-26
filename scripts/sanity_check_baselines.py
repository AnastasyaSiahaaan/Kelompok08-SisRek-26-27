"""Run deterministic sanity checks for the five warm-candidate baselines."""

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "src"))

from baseline_common import (  # noqa: E402
    load_data,
    load_items_train_only,
    make_user_groups,
)
from config import (  # noqa: E402
    HYBRID_CONFIG,
    ITEM_KNN_CONFIG,
    MF_CONFIG,
    POPULARITY_CONFIG,
    RANDOM_SEED,
    TFIDF_CONFIG,
)
from item_knn_baseline import (  # noqa: E402
    build_binary_matrix,
    compute_item_norms,
    score_user,
)

OUTPUT_DIR = BASE_DIR / "results" / "w6"
EXPECTED_CANDIDATES = 22_753
MODEL_NAMES = ("popularity", "mf", "tfidf_cbf", "hybrid", "item_knn")
TEXT_COLUMNS = (
    "title",
    "main_category",
    "categories",
    "features",
    "description",
    "content_text_basic",
)


def choose_sanity_users(users, activity):
    evaluable_ids = set(users["user_id"].astype(str))
    grouped = make_user_groups(activity)
    grouped["user_id"] = grouped["user_id"].astype(str)
    grouped["activity_group"] = grouped["activity_group"].astype(str)
    eligible = grouped[grouped["user_id"].isin(evaluable_ids)]

    samples = []
    for group in ("Low", "Medium", "High"):
        group_users = eligible[eligible["activity_group"] == group]
        if len(group_users) < 7:
            raise ValueError(
                f"Only {len(group_users)} evaluable users are available in {group}."
            )
        samples.append(
            group_users.sample(n=7, random_state=RANDOM_SEED)
        )

    selected = pd.concat(samples, ignore_index=True)
    if selected["user_id"].nunique() != 21:
        raise AssertionError("Expected 21 distinct sanity-check users.")
    return selected[
        ["user_id", "activity_group", "train_interactions"]
    ].rename(columns={"activity_group": "group"})


def fit_mf(train):
    user_ids = train["user_id"].drop_duplicates().tolist()
    item_ids = train["item_id"].drop_duplicates().tolist()
    user_to_idx = {user_id: index for index, user_id in enumerate(user_ids)}
    item_to_idx = {item_id: index for index, item_id in enumerate(item_ids)}

    pairs = train.groupby(
        ["user_id", "item_id"], as_index=False
    )["rating"].mean()
    matrix = coo_matrix(
        (
            pairs["rating"].astype(float).to_numpy(),
            (
                pairs["user_id"].map(user_to_idx).to_numpy(),
                pairs["item_id"].map(item_to_idx).to_numpy(),
            ),
        ),
        shape=(len(user_ids), len(item_ids)),
    ).tocsr()

    n_components = min(MF_CONFIG["n_components"], min(matrix.shape) - 1)
    model = TruncatedSVD(
        n_components=n_components,
        n_iter=MF_CONFIG["n_iter"],
        random_state=MF_CONFIG["random_state"],
    )
    user_factors = model.fit_transform(matrix)
    return user_to_idx, item_to_idx, user_factors, model.components_.T


def fit_tfidf(train):
    items = load_items_train_only(train)
    text_columns = [column for column in TEXT_COLUMNS if column in items.columns]
    if not text_columns:
        raise ValueError("No item text columns were found in items.csv.")

    items["combined_text"] = (
        items[text_columns].fillna("").astype(str).agg(" ".join, axis=1)
    )
    vectorizer = TfidfVectorizer(
        max_features=TFIDF_CONFIG["max_features"],
        stop_words=TFIDF_CONFIG["stop_words"],
        min_df=TFIDF_CONFIG["min_df"],
        ngram_range=TFIDF_CONFIG["ngram_range"],
        dtype=np.float32,
    )
    matrix = vectorizer.fit_transform(items["combined_text"])
    if matrix.shape[0] != EXPECTED_CANDIDATES:
        raise AssertionError(
            f"Expected {EXPECTED_CANDIDATES} TF-IDF documents; got {matrix.shape[0]}."
        )
    item_to_idx = {
        item_id: index for index, item_id in enumerate(items["item_id"].astype(str))
    }
    return items, matrix, item_to_idx


def rank_scores(scores, candidate_ids, seen, use_argpartition=False):
    scores = np.asarray(scores, dtype=np.float64).copy()
    if len(scores) != len(candidate_ids):
        raise ValueError("Score vector and candidate list lengths differ.")

    for position, item_id in enumerate(candidate_ids):
        if item_id in seen:
            scores[position] = -np.inf

    valid = np.flatnonzero(np.isfinite(scores))
    k = min(10, len(valid))
    if not k:
        return [], []

    if use_argpartition and k < len(valid):
        selected = valid[np.argpartition(scores[valid], -k)[-k:]]
    else:
        selected = valid

    ordered = sorted(
        selected,
        key=lambda position: (-scores[position], candidate_ids[position]),
    )[:k]
    return (
        [candidate_ids[position] for position in ordered],
        [float(scores[position]) for position in ordered],
    )


def generate_rankings(train, candidates, sanity_users):
    candidate_ids = candidates["item_id"].astype(str).tolist()
    if len(candidate_ids) != EXPECTED_CANDIDATES or len(set(candidate_ids)) != EXPECTED_CANDIDATES:
        raise AssertionError(
            f"Expected {EXPECTED_CANDIDATES} unique warm candidates; got {len(candidate_ids)}."
        )

    train_seen = train.groupby("user_id")["item_id"].apply(set).to_dict()
    positive = train[
        train["rating"] >= POPULARITY_CONFIG["positive_threshold"]
    ]
    positive = positive.copy()
    positive["user_id"] = positive["user_id"].astype(str)
    positive["item_id"] = positive["item_id"].astype(str)
    positive_history = positive.groupby("user_id")["item_id"].apply(list).to_dict()
    popularity = positive.groupby("item_id").size().to_dict()

    rankings = {name: {} for name in MODEL_NAMES}

    # Popularity
    popularity_scores = np.array(
        [popularity.get(item_id, 0) for item_id in candidate_ids],
        dtype=np.float64,
    )
    for user_id in sanity_users:
        ids, scores = rank_scores(
            popularity_scores, candidate_ids, train_seen.get(user_id, set())
        )
        rankings["popularity"][user_id] = (ids, scores)

    # Matrix factorization
    user_to_idx, item_to_idx, user_factors, item_factors = fit_mf(train)
    missing_mf_items = set(candidate_ids) - set(item_to_idx)
    if missing_mf_items:
        raise AssertionError(
            f"MF is missing {len(missing_mf_items)} warm candidate items."
        )
    candidate_factors = item_factors[
        np.array([item_to_idx[item_id] for item_id in candidate_ids], dtype=int)
    ]
    for user_id in sanity_users:
        if user_id not in user_to_idx:
            rankings["mf"][user_id] = ([], [])
            continue
        scores = user_factors[user_to_idx[user_id]] @ candidate_factors.T
        rankings["mf"][user_id] = rank_scores(
            scores,
            candidate_ids,
            train_seen.get(user_id, set()),
            use_argpartition=True,
        )

    # TF-IDF CBF
    _, text_matrix, text_item_to_idx = fit_tfidf(train)
    candidate_text = text_matrix[
        np.array([text_item_to_idx[item_id] for item_id in candidate_ids], dtype=int)
    ]
    for user_id in sanity_users:
        history = [
            text_item_to_idx[item_id]
            for item_id in positive_history.get(user_id, [])
            if item_id in text_item_to_idx
        ]
        if not history:
            rankings["tfidf_cbf"][user_id] = ([], [])
            continue
        profile = normalize(np.asarray(text_matrix[history].mean(axis=0)))
        scores = np.asarray(profile @ candidate_text.T).ravel()
        rankings["tfidf_cbf"][user_id] = rank_scores(
            scores, candidate_ids, train_seen.get(user_id, set())
        )

    # Hybrid uses the configured MF and TF-IDF components and per-user min-max scores.
    hybrid_user_to_idx, hybrid_item_to_idx, hybrid_user_factors, hybrid_item_factors = fit_mf(train)
    _, hybrid_text, hybrid_text_idx = fit_tfidf(train)
    if set(candidate_ids) - set(hybrid_item_to_idx) or set(candidate_ids) - set(hybrid_text_idx):
        raise AssertionError("Hybrid is missing one or more warm candidates.")
    hybrid_mf_candidates = hybrid_item_factors[
        np.array([hybrid_item_to_idx[item_id] for item_id in candidate_ids], dtype=int)
    ]
    hybrid_text_candidates = hybrid_text[
        np.array([hybrid_text_idx[item_id] for item_id in candidate_ids], dtype=int)
    ]

    def minmax(values):
        low, high = values.min(), values.max()
        if high == low:
            return np.zeros_like(values, dtype=float)
        return (values - low) / (high - low)

    alpha = HYBRID_CONFIG["alpha"]
    for user_id in sanity_users:
        mf_scores = (
            hybrid_user_factors[hybrid_user_to_idx[user_id]] @ hybrid_mf_candidates.T
            if user_id in hybrid_user_to_idx
            else np.zeros(len(candidate_ids), dtype=float)
        )
        history = [
            hybrid_text_idx[item_id]
            for item_id in positive_history.get(user_id, [])
            if item_id in hybrid_text_idx
        ]
        if history:
            profile = normalize(np.asarray(hybrid_text[history].mean(axis=0)))
            cbf_scores = np.asarray(profile @ hybrid_text_candidates.T).ravel()
        else:
            cbf_scores = np.zeros(len(candidate_ids), dtype=float)
        scores = alpha * minmax(mf_scores) + (1 - alpha) * minmax(cbf_scores)
        rankings["hybrid"][user_id] = rank_scores(
            scores, candidate_ids, train_seen.get(user_id, set())
        )

    # Item-kNN; candidates without positive training interactions retain score zero.
    matrix, knn_user_idx, knn_item_idx, _ = build_binary_matrix(
        train, POPULARITY_CONFIG["positive_threshold"]
    )
    matrix_t = matrix.T.tocsr()
    norms = compute_item_norms(matrix)
    scored_positions = np.array(
        [i for i, item_id in enumerate(candidate_ids) if item_id in knn_item_idx],
        dtype=np.int32,
    )
    candidate_columns = np.array(
        [knn_item_idx[candidate_ids[position]] for position in scored_positions],
        dtype=np.int32,
    )
    for user_id in sanity_users:
        scores = np.zeros(len(candidate_ids), dtype=np.float32)
        if user_id in knn_user_idx:
            model_scores = score_user(
                matrix[knn_user_idx[user_id]].indices,
                matrix_t,
                norms,
                candidate_columns,
                ITEM_KNN_CONFIG["shrinkage"],
            )
            scores[scored_positions] = model_scores
        rankings["item_knn"][user_id] = rank_scores(
            scores, candidate_ids, train_seen.get(user_id, set())
        )

    return rankings


def ranking_signature(ranking):
    return hashlib.sha256("\n".join(ranking[0]).encode("utf-8")).hexdigest()


def main(output_dir=OUTPUT_DIR):
    output_dir = Path(output_dir)
    if not output_dir.is_absolute():
        output_dir = BASE_DIR / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    train, validation, users, candidates, activity = load_data()
    sanity_users = choose_sanity_users(users, activity)
    sanity_users.to_csv(output_dir / "sanity_users.csv", index=False)
    selected_ids = sanity_users["user_id"].astype(str).tolist()

    first_run = generate_rankings(train, candidates, selected_ids)
    second_run = generate_rankings(train, candidates, selected_ids)

    train_seen = train.groupby("user_id")["item_id"].apply(
        lambda values: set(values.astype(str))
    ).to_dict()
    user_interactions = train.groupby("user_id").size().to_dict()
    relevant = (
        validation[validation["rating"] >= 4]
        .assign(
            user_id=lambda frame: frame["user_id"].astype(str),
            item_id=lambda frame: frame["item_id"].astype(str),
        )
        .groupby("user_id")["item_id"]
        .apply(set)
        .to_dict()
    )
    candidate_set = set(candidates["item_id"].astype(str))

    checks = []
    topn_rows = []
    for model in MODEL_NAMES:
        for user_id in selected_ids:
            first_ids, first_scores = first_run[model][user_id]
            second_ids, second_scores = second_run[model][user_id]
            seen = train_seen.get(user_id, set())
            statuses = {
                "exactly_10": len(first_ids) == 10,
                "no_duplicates": len(first_ids) == len(set(first_ids)),
                "no_seen_items": not (set(first_ids) & seen),
                "all_warm_candidates": set(first_ids).issubset(candidate_set),
                "finite_scores": (
                    len(first_scores) == len(first_ids)
                    and len(second_scores) == len(second_ids)
                    and all(np.isfinite(first_scores))
                    and all(np.isfinite(second_scores))
                ),
                "deterministic": first_ids == second_ids,
            }
            failure_reasons = [
                f"{name}: {detail}"
                for name, passed, detail in (
                    ("exactly_10", statuses["exactly_10"], f"got {len(first_ids)} items"),
                    ("no_duplicates", statuses["no_duplicates"], "duplicate item IDs found"),
                    ("no_seen_items", statuses["no_seen_items"], "a training-seen item was recommended"),
                    ("all_warm_candidates", statuses["all_warm_candidates"], "non-warm candidate found"),
                    ("finite_scores", statuses["finite_scores"], "a returned score was non-finite"),
                    ("deterministic", statuses["deterministic"], "the two ranked item lists differ"),
                )
                if not passed
            ]
            checks.append(
                {
                    "model": model,
                    "user_id": user_id,
                    "group": sanity_users.set_index("user_id").loc[user_id, "group"],
                    **{
                        f"check_{name}": "PASS" if passed else "FAIL"
                        for name, passed in statuses.items()
                    },
                    "run1_signature": ranking_signature((first_ids, first_scores)),
                    "run2_signature": ranking_signature((second_ids, second_scores)),
                    "failure_reason": "; ".join(failure_reasons),
                }
            )

            for rank, (item_id, score) in enumerate(
                zip(first_ids, first_scores), start=1
            ):
                topn_rows.append(
                    {
                        "user_id": user_id,
                        "group": sanity_users.set_index("user_id").loc[user_id, "group"],
                        "model": model,
                        "rank": rank,
                        "item_id": item_id,
                        "title": "",
                        "score": score,
                        "hit": item_id in relevant.get(user_id, set()),
                        "train_interactions": int(user_interactions.get(user_id, 0)),
                    }
                )

    check_frame = pd.DataFrame(checks)
    check_frame.to_csv(output_dir / "sanity_checks.csv", index=False)

    topn = pd.DataFrame(topn_rows)
    train_items = load_items_train_only(train)
    titles = train_items.set_index("item_id")["title"].to_dict()
    topn["title"] = topn["item_id"].map(titles).fillna("")
    topn[
        [
            "user_id",
            "group",
            "model",
            "rank",
            "item_id",
            "title",
            "hit",
            "train_interactions",
        ]
    ].to_csv(output_dir / "sample_topn.csv", index=False)

    check_columns = [column for column in check_frame if column.startswith("check_")]
    summary = (
        check_frame.melt(
            id_vars=["model"],
            value_vars=check_columns,
            var_name="check",
            value_name="status",
        )
        .groupby(["model", "check", "status"])
        .size()
        .unstack("status", fill_value=0)
        .reindex(columns=["PASS", "FAIL"], fill_value=0)
    )
    print("Sanity-check PASS/FAIL counts per model and check:")
    print(summary.to_string())
    failures = check_frame[check_frame["failure_reason"] != ""]
    if not failures.empty:
        print("\nFAIL root causes:")
        print(
            failures[["model", "user_id", "failure_reason"]]
            .to_string(index=False)
        )
        raise SystemExit(1)
    print(f"\nEvidence written to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Output directory (default: results/w6).",
    )
    main(parser.parse_args().output_dir)
