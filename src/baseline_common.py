from pathlib import Path
import os

import numpy as np
import pandas as pd

from config import TRACK_A_ACTIVITY_BINS, TRACK_A_ACTIVITY_LABELS


BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
SUPPORT_DIR = BASE_DIR / "data" / "supporting"
RESULT_DIR = Path(
    os.environ.get("RECOMMENDER_RESULTS_DIR", BASE_DIR / "results")
)

RESULT_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_TRAIN_ROWS = 427_957
EXPECTED_TRAIN_USERS = 54_483
EXPECTED_TRAIN_ITEMS = 22_753
EXPECTED_WARM_CANDIDATES = 22_753


def assert_training_integrity(train):
    observed = (
        len(train),
        train["user_id"].nunique(),
        train["item_id"].nunique(),
    )
    expected = (
        EXPECTED_TRAIN_ROWS,
        EXPECTED_TRAIN_USERS,
        EXPECTED_TRAIN_ITEMS,
    )
    if observed != expected:
        raise AssertionError(
            "Training data shape changed: "
            f"expected rows/users/items={expected}, observed={observed}"
        )


def _item_ids(values):
    if isinstance(values, pd.DataFrame):
        if "item_id" not in values.columns:
            raise ValueError("Candidate DataFrame must contain an item_id column.")
        values = values["item_id"]
    return [str(item_id) for item_id in values]


def assert_temporal_split(train, validation):
    if "timestamp" not in train or "timestamp" not in validation:
        raise AssertionError("Temporal split check requires timestamp columns.")
    if train.empty or validation.empty:
        raise AssertionError("Temporal split check requires non-empty data.")

    def to_utc(series):
        if pd.api.types.is_numeric_dtype(series):
            return pd.to_datetime(series, unit="ms", utc=True, errors="coerce")
        return pd.to_datetime(series, utc=True, errors="coerce")

    train_timestamps = to_utc(train["timestamp"])
    validation_timestamps = to_utc(validation["timestamp"])
    if train_timestamps.isna().any() or validation_timestamps.isna().any():
        raise AssertionError("Temporal split contains missing or invalid timestamps.")
    train_max = train_timestamps.max()
    validation_min = validation_timestamps.min()
    print(f"Training max timestamp (UTC): {train_max.isoformat()}")
    print(f"Validation min timestamp (UTC): {validation_min.isoformat()}")
    if train_max >= validation_min:
        raise AssertionError(
            "Temporal split violation: maximum training timestamp must be "
            "earlier than minimum validation timestamp."
        )


def assert_same_candidates(ranked_candidates, expected_candidates):
    ranked_ids = _item_ids(ranked_candidates)
    expected_ids = _item_ids(expected_candidates)
    ranked_set = set(ranked_ids)
    expected_set = set(expected_ids)
    if len(expected_ids) != EXPECTED_WARM_CANDIDATES or len(expected_set) != EXPECTED_WARM_CANDIDATES:
        raise AssertionError(
            "Expected candidate universe must contain exactly "
            f"{EXPECTED_WARM_CANDIDATES} unique warm items; got "
            f"{len(expected_ids)} rows and {len(expected_set)} unique."
        )
    if len(ranked_ids) != len(ranked_set):
        raise AssertionError("Model candidate universe contains duplicate item IDs.")
    if ranked_set != expected_set:
        missing = sorted(expected_set - ranked_set)[:5]
        extra = sorted(ranked_set - expected_set)[:5]
        raise AssertionError(
            "Model must rank the exact warm candidate universe "
            f"({EXPECTED_WARM_CANDIDATES} items); missing={missing}, extra={extra}."
        )


def assert_no_seen_items(rankings, train):
    seen_by_user = (
        train.assign(
            user_id=train["user_id"].astype(str),
            item_id=train["item_id"].astype(str),
        )
        .groupby("user_id")["item_id"]
        .apply(set)
        .to_dict()
    )
    for user_id, ranked_items in rankings.items():
        seen = seen_by_user.get(str(user_id), set())
        overlap = seen.intersection(str(item_id) for item_id in ranked_items)
        if overlap:
            raise AssertionError(
                f"Ranking for user {user_id} contains training-seen items: "
                f"{sorted(overlap)[:5]}."
            )


def assert_top10_unique(rankings):
    for user_id, ranked_items in rankings.items():
        top10 = [str(item_id) for item_id in list(ranked_items)[:10]]
        if len(top10) != len(set(top10)):
            raise AssertionError(
                f"Top-10 ranking for user {user_id} contains duplicate item IDs."
            )


def load_data():
    """Memuat data train, validation warm, kandidat, dan aktivitas pengguna."""
    train = pd.read_csv(
        RAW_DIR / "interactions_train.csv",
        dtype={"user_id": str, "item_id": str},
    )
    assert_training_integrity(train)

    validation = pd.read_csv(
        SUPPORT_DIR / "interactions_validation_warm.csv",
        dtype={"user_id": str, "item_id": str},
    )
    assert_temporal_split(train, validation)

    users = pd.read_csv(
        SUPPORT_DIR / "evaluable_users_validation_warm.csv",
        dtype={"user_id": str},
    )

    candidates = pd.read_csv(
        RAW_DIR / "candidate_items_warm.csv",
        dtype={"item_id": str},
    )
    assert_same_candidates(candidates, candidates)

    activity = pd.read_csv(
        SUPPORT_DIR / "user_activity_train.csv",
        dtype={"user_id": str},
    )

    return train, validation, users, candidates, activity


def load_items_train_only(train):
    train_item_ids = set(train["item_id"].astype(str))
    if len(train_item_ids) != EXPECTED_TRAIN_ITEMS:
        raise AssertionError(
            f"Expected {EXPECTED_TRAIN_ITEMS} training item IDs, "
            f"got {len(train_item_ids)}."
        )

    candidate_items = pd.read_csv(
        RAW_DIR / "candidate_items_warm.csv",
        dtype={"item_id": str},
    )
    candidate_item_ids = set(candidate_items["item_id"])
    if candidate_item_ids != train_item_ids:
        raise AssertionError(
            "Warm candidate IDs do not match the training item IDs."
        )

    items = pd.read_csv(
        RAW_DIR / "items.csv",
        dtype={"item_id": str},
    )
    items["item_id"] = items["item_id"].astype(str)
    if items["item_id"].duplicated().any():
        raise AssertionError("items.csv contains duplicate item IDs.")

    train_items = items[items["item_id"].isin(train_item_ids)].copy()
    if len(train_items) != EXPECTED_TRAIN_ITEMS:
        raise AssertionError(
            f"Expected {EXPECTED_TRAIN_ITEMS} training metadata documents, "
            f"got {len(train_items)}."
        )
    if set(train_items["item_id"]) != train_item_ids:
        raise AssertionError("Some training items have no metadata.")
    return train_items.reset_index(drop=True)


def make_user_groups(activity):
    """
    Membagi pengguna menjadi Low, Medium, dan High berdasarkan
    jumlah interaksi di data training, dengan batas tetap (pd.cut):
    Low = 1-5, Medium = 6-8, High >= 9.

    Pengguna dengan jumlah interaksi sama selalu berada pada
    kelompok yang sama.
    """
    activity = activity.copy()

    activity["activity_group"] = pd.cut(
        activity["train_interactions"],
        bins=TRACK_A_ACTIVITY_BINS,
        labels=TRACK_A_ACTIVITY_LABELS,
        include_lowest=True,
    )

    return activity


def calculate_recall_ndcg_at_k(recommendations, relevant_items, k=10):
    if k <= 0:
        raise ValueError("k must be a positive integer.")

    relevant_items = set(relevant_items)
    if not relevant_items:
        return None

    hits = [
        1 if item_id in relevant_items else 0
        for item_id in list(recommendations)[:k]
    ]
    recall = sum(hits) / len(relevant_items)
    dcg = sum(
        hit / np.log2(rank + 1)
        for rank, hit in enumerate(hits, start=1)
    )
    ideal_length = min(len(relevant_items), k)
    idcg = sum(
        1 / np.log2(rank + 1)
        for rank in range(1, ideal_length + 1)
    )
    ndcg = dcg / idcg if idcg else 0.0
    return recall, ndcg


def recompute_from_user_metrics(model_name, result_dir=None):
    """
    Hitung ulang _overall_metrics.csv dan _by_activity_group.csv dari
    _user_metrics.csv sebagai satu-satunya sumber kebenaran.

    Gunakan fungsi ini untuk memastikan konsistensi antara file ringkasan
    dan data per-user.

    Parameters
    ----------
    model_name : str
        Nama model; akan membaca ``{model_name}_user_metrics.csv``.
    result_dir : Path, optional
        Direktori hasil; default RESULT_DIR.

    Returns
    -------
    overall_dict : dict
        {"Recall@10": float, "NDCG@10": float, ...} (micro-average)
    group_dict : dict
        {"Low": {...}, "Medium": {...}, "High": {...}}
    n_users : int
    """
    if result_dir is None:
        result_dir = RESULT_DIR
    result_dir = Path(result_dir)

    um = pd.read_csv(
        result_dir / f"{model_name}_user_metrics.csv",
        dtype={"user_id": str},
    )

    metric_cols = [c for c in ["Recall@10", "NDCG@10", "HitRate@10", "MRR@10"]
                   if c in um.columns]

    # Overall: micro-average
    overall_vals = um[metric_cols].mean()
    overall_dict = overall_vals.to_dict()

    overall_df = overall_vals.to_frame().T
    overall_df.insert(0, "model", model_name)
    overall_df.to_csv(
        result_dir / f"{model_name}_overall_metrics.csv", index=False
    )

    # Per-group
    group_dict = {}
    if "activity_group" in um.columns:
        agg = {"users": ("user_id", "nunique")}
        for col in metric_cols:
            safe = col.replace("@", "_at_")
            agg[safe] = (col, "mean")
        grouped = (
            um.groupby("activity_group", as_index=False)
            .agg(**agg)
        )
        grouped.insert(0, "model", model_name)
        grouped.to_csv(
            result_dir / f"{model_name}_by_activity_group.csv", index=False
        )
        for _, row in grouped.iterrows():
            grp = row["activity_group"]
            group_dict[grp] = {col: row[col.replace("@", "_at_")] for col in metric_cols
                                if col.replace("@", "_at_") in row}

    return overall_dict, group_dict, len(um)


def evaluate_rankings(
    model_name,
    rankings,
    train,
    validation,
    users,
    candidates,
    activity,
):
    """
    Mengevaluasi rekomendasi menggunakan Recall@10 dan NDCG@10.

    Item relevan: rating validation >= 4.
    Kandidat: candidate_items_warm.csv.
    Item yang sudah muncul di train dikeluarkan dari rekomendasi
    dan dari himpunan item relevan.
    """
    assert_top10_unique(rankings)
    candidate_items = set(candidates["item_id"].astype(str))
    evaluated_users = set(users["user_id"].astype(str))

    train = train.copy()
    validation = validation.copy()

    train["user_id"] = train["user_id"].astype(str)
    train["item_id"] = train["item_id"].astype(str)

    validation["user_id"] = validation["user_id"].astype(str)
    validation["item_id"] = validation["item_id"].astype(str)

    # Item yang telah berinteraksi dengan pengguna pada data train.
    seen = (
        train.groupby("user_id")["item_id"]
        .apply(set)
        .to_dict()
    )

    # Item relevan dari data validation.
    relevant_rows = validation[
        validation["user_id"].isin(evaluated_users)
        & (validation["rating"] >= 4)
    ]

    relevant = (
        relevant_rows.groupby("user_id")["item_id"]
        .apply(lambda values: set(values.astype(str)) & candidate_items)
        .to_dict()
    )

    # Kelompok aktivitas ditentukan dari data training.
    grouped_activity = make_user_groups(activity)

    group_map = (
        grouped_activity
        .set_index("user_id")["activity_group"]
        .to_dict()
    )

    rows = []
    evaluated_rankings = {}

    for user_id in sorted(evaluated_users):
        # Item relevan harus berada dalam kandidat dan belum muncul di train.
        relevant_items = (
            relevant.get(user_id, set())
            - seen.get(user_id, set())
        )

        # Pengguna tanpa item relevan tidak dihitung dalam metrik.
        if not relevant_items:
            continue

        # Pastikan rekomendasi hanya berisi kandidat yang belum dilihat,
        # tanpa duplikasi, dan maksimal 10 item.
        recommendations = []

        for item_id in rankings.get(user_id, []):
            item_id = str(item_id)

            if (
                item_id in candidate_items
                and item_id not in seen.get(user_id, set())
                and item_id not in recommendations
            ):
                recommendations.append(item_id)

            if len(recommendations) == 10:
                break
        evaluated_rankings[user_id] = recommendations

        metric_values = calculate_recall_ndcg_at_k(
            recommendations,
            relevant_items,
            k=10,
        )
        if metric_values is None:
            continue
        recall, ndcg = metric_values
        hits = [
            1 if item_id in relevant_items else 0
            for item_id in recommendations
        ]

        # HitRate@10
        hit_rate = 1.0 if sum(hits) > 0 else 0.0

        # MRR@10
        first_hit = next((i + 1 for i, h in enumerate(hits) if h == 1), 0)
        mrr = 1.0 / first_hit if first_hit > 0 else 0.0

        rows.append({
            "user_id": user_id,
            "activity_group": str(
                group_map.get(user_id, "Unknown")
            ),
            "Recall@10": recall,
            "NDCG@10": ndcg,
            "HitRate@10": hit_rate,
            "MRR@10": mrr,
        })

    assert_no_seen_items(evaluated_rankings, train)
    assert_top10_unique(evaluated_rankings)
    user_metrics = pd.DataFrame(rows)

    # Simpan metrik masing-masing pengguna.
    user_path = RESULT_DIR / f"{model_name}_user_metrics.csv"
    user_metrics.to_csv(user_path, index=False)

    if user_metrics.empty:
        print(
            "Tidak ada pengguna yang dapat dievaluasi. "
            "Periksa data dan candidate protocol."
        )
        return

    # Metrik keseluruhan: rata-rata per pengguna.
    metric_cols = [c for c in ["Recall@10", "NDCG@10", "HitRate@10", "MRR@10"] if c in user_metrics.columns]
    overall = (
        user_metrics[metric_cols]
        .mean()
        .to_frame()
        .T
    )

    overall.insert(0, "model", model_name)

    # Metrik berdasarkan kelompok aktivitas pengguna.
    grouped = (
        user_metrics.groupby("activity_group", as_index=False)
        .agg(
            users=("user_id", "nunique"),
            Recall_at_10=("Recall@10", "mean"),
            NDCG_at_10=("NDCG@10", "mean"),
            HitRate_at_10=("HitRate@10", "mean"),
            MRR_at_10=("MRR@10", "mean"),
        )
    )

    grouped.insert(0, "model", model_name)

    # Simpan ringkasan hasil.
    overall.to_csv(
        RESULT_DIR / f"{model_name}_overall_metrics.csv",
        index=False,
    )

    grouped.to_csv(
        RESULT_DIR / f"{model_name}_by_activity_group.csv",
        index=False,
    )

    print(f"\n=== {model_name.upper()} — OVERALL ===")
    print(overall.to_string(index=False))

    print(f"\n=== {model_name.upper()} — BY ACTIVITY GROUP ===")
    print(grouped.to_string(index=False))

    print("Jumlah pengguna dievaluasi:", len(user_metrics))
    print("File hasil:", user_path)