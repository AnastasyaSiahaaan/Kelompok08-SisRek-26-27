"""
Tuning lanjutan Hybrid Baru — grid search diperluas di sekitar
titik terbaik sejauh ini: w_knn=0.5, w_cbf=0.3, w_pop6m=0.3
(Recall@10=0.0262, NDCG@10=0.0155 dari 61 run sebelumnya).

Grid baru: w_knn {0.5,0.6,0.7} x w_cbf {0.1,0.2,0.3} x w_pop6m {0.3,0.4,0.5}
= 27 kombinasi, skip yang sudah ada di experiment_log.csv.

Jalankan: python src/tune_hybrid_new_extended.py
Test set TIDAK disentuh.
"""

import sys
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

sys.path.insert(0, str(Path(__file__).resolve().parent))

from baseline_common import load_data, evaluate_rankings, RAW_DIR, RESULT_DIR
from config import (
    ITEM_KNN_CONFIG, TFIDF_CONFIG, POP_RECENCY_CONFIG,
    POPULARITY_CONFIG, HYBRID_NEW_SEARCH_SPACE, RANDOM_SEED, make_run_id,
)
from experiment_log import log_run


# ---------------------------------------------------------------------------
# Helpers (sama dengan hybrid_new_baseline.py)
# ---------------------------------------------------------------------------

def build_popularity_6m(train, window_days, pos_threshold):
    positive = train[train["rating"] >= pos_threshold].copy()
    ts = positive["timestamp"].astype(float)
    if ts.max() > 1e11:
        ts = ts / 1000.0
    positive = positive.copy()
    positive["_ts"] = ts
    cutoff = ts.max() - window_days * 24 * 3600
    recent = positive[positive["_ts"] >= cutoff]
    return recent.groupby("item_id").size().to_dict()


def build_binary_matrix(train, pos_threshold):
    positive = train[train["rating"] >= pos_threshold].copy()
    positive["user_id"] = positive["user_id"].astype(str)
    positive["item_id"] = positive["item_id"].astype(str)
    positive = positive.drop_duplicates(["user_id", "item_id"])
    user_ids = positive["user_id"].unique().tolist()
    item_ids = positive["item_id"].unique().tolist()
    user_to_idx = {u: i for i, u in enumerate(user_ids)}
    item_to_idx = {item: i for i, item in enumerate(item_ids)}
    rows = positive["user_id"].map(user_to_idx).values
    cols = positive["item_id"].map(item_to_idx).values
    data = np.ones(len(positive), dtype=np.float32)
    R_bin = csr_matrix((data, (rows, cols)), shape=(len(user_ids), len(item_ids)))
    R_bin_T = R_bin.T.tocsr()
    norms = np.asarray(np.sqrt(R_bin.power(2).sum(axis=0))).ravel().astype(np.float32)
    return R_bin, R_bin_T, norms, user_to_idx, item_to_idx


def knn_score_user(u_hist_indices, R_bin_T, norms, cand_cols, shrinkage):
    if len(u_hist_indices) == 0:
        return np.zeros(len(cand_cols), dtype=np.float32)
    R_hist = R_bin_T[u_hist_indices, :]
    R_cand = R_bin_T[cand_cols, :]
    C_sub = R_hist.dot(R_cand.T).toarray().astype(np.float64)
    norms_hist = norms[u_hist_indices][:, np.newaxis]
    norms_cand = norms[cand_cols][np.newaxis, :]
    denom = norms_hist * norms_cand + shrinkage
    return (C_sub / denom).sum(axis=0).astype(np.float32)


def build_tfidf(train, pos_threshold, tfidf_config):
    items_df = pd.read_csv(RAW_DIR / "items.csv", dtype={"item_id": str})
    items_df["item_id"] = items_df["item_id"].astype(str)
    text_cols = [c for c in ["title", "main_category", "categories", "features",
                              "description", "content_text_basic"] if c in items_df.columns]
    items_df["combined_text"] = items_df[text_cols].fillna("").astype(str).agg(" ".join, axis=1)
    items_df = items_df.drop_duplicates("item_id").reset_index(drop=True)
    vectorizer = TfidfVectorizer(
        max_features=tfidf_config["max_features"],
        stop_words=tfidf_config["stop_words"],
        min_df=tfidf_config["min_df"],
        ngram_range=tfidf_config["ngram_range"],
        dtype=np.float32,
    )
    X = vectorizer.fit_transform(items_df["combined_text"])
    item_to_idx = {item: i for i, item in enumerate(items_df["item_id"])}
    positive = train[train["rating"] >= pos_threshold].copy()
    positive["user_id"] = positive["user_id"].astype(str)
    positive["item_id"] = positive["item_id"].astype(str)
    user_items = (
        positive.groupby("user_id")["item_id"]
        .apply(lambda s: [item_to_idx[i] for i in s if i in item_to_idx])
        .to_dict()
    )
    return X, item_to_idx, user_items


def minmax(scores):
    lo, hi = scores.min(), scores.max()
    if hi == lo:
        return np.zeros_like(scores, dtype=np.float64)
    return (scores - lo) / (hi - lo)


def existing_run_ids():
    log_path = RESULT_DIR / "experiment_log.csv"
    if not log_path.exists():
        return set()
    return set(pd.read_csv(log_path)["run_id"].tolist())


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Memuat data...")
    train, validation, users, candidates, activity = load_data()
    train = train.copy()
    train["user_id"] = train["user_id"].astype(str)
    train["item_id"] = train["item_id"].astype(str)

    shrinkage    = ITEM_KNN_CONFIG["shrinkage"]
    window_days  = POP_RECENCY_CONFIG["window_days"]
    pos_threshold = POPULARITY_CONFIG["positive_threshold"]

    candidate_ids_all = candidates["item_id"].astype(str).tolist()
    cand_global_map   = {item: i for i, item in enumerate(candidate_ids_all)}
    n_cand_all        = len(candidate_ids_all)

    # Build Pop6M
    print("Membangun Popularity Recency (6M)...")
    pop_counts  = build_popularity_6m(train, window_days, pos_threshold)
    pop_values  = np.array([pop_counts.get(item, 0) for item in candidate_ids_all], dtype=np.float64)
    lo, hi      = pop_values.min(), pop_values.max()
    pop_norm    = (pop_values - lo) / (hi - lo) if hi > lo else np.zeros(n_cand_all)

    # Build kNN
    print("Membangun Item-kNN...")
    R_bin, R_bin_T, knn_norms, knn_user_to_idx, knn_item_to_idx = build_binary_matrix(train, pos_threshold)
    cand_knn_ids    = [item for item in candidate_ids_all if item in knn_item_to_idx]
    cand_knn_cols   = np.array([knn_item_to_idx[item] for item in cand_knn_ids], dtype=np.int32)
    cand_knn_global = np.array([cand_global_map[item] for item in cand_knn_ids], dtype=np.int32)

    # Build TF-IDF
    print("Membangun TF-IDF CBF...")
    X_tfidf, cbf_item_to_idx, cbf_user_items = build_tfidf(train, pos_threshold, TFIDF_CONFIG)
    cand_cbf_ids    = [item for item in candidate_ids_all if item in cbf_item_to_idx]
    cand_cbf_idx    = np.array([cbf_item_to_idx[item] for item in cand_cbf_ids], dtype=np.int32)
    cand_cbf_global = np.array([cand_global_map[item] for item in cand_cbf_ids], dtype=np.int32)
    X_cand_cbf      = X_tfidf[cand_cbf_idx]

    train_seen = train.groupby("user_id")["item_id"].apply(set).to_dict()
    existing   = existing_run_ids()

    # Grid search
    grid = list(itertools.product(
        HYBRID_NEW_SEARCH_SPACE["w_knn"],
        HYBRID_NEW_SEARCH_SPACE["w_cbf"],
        HYBRID_NEW_SEARCH_SPACE["w_pop6m"],
    ))

    print(f"\nTotal kombinasi: {len(grid)}")
    results = []

    for w_knn, w_cbf, w_pop6m in grid:
        run_id = make_run_id("hybrid_new", {"wknn": w_knn, "wcbf": w_cbf, "wpop": w_pop6m})

        if run_id in existing:
            # Baca dari log
            log_df = pd.read_csv(RESULT_DIR / "experiment_log.csv")
            row = log_df[log_df["run_id"] == run_id]
            if not row.empty:
                r = row.iloc[0]
                results.append((w_knn, w_cbf, w_pop6m, r["recall_at_10"], r["ndcg_at_10"]))
                print(f"  Skip (sudah ada): {run_id}  Recall={r['recall_at_10']:.4f}  NDCG={r['ndcg_at_10']:.4f}")
            continue

        print(f"\n  Run: {run_id}  (kNN={w_knn}, CBF={w_cbf}, Pop={w_pop6m})")

        rankings = {}
        n_users  = len(users)

        for i, user_id in enumerate(users["user_id"].astype(str)):
            if (i + 1) % 2000 == 0:
                print(f"    Progress: {i+1}/{n_users}", flush=True)

            seen   = train_seen.get(user_id, set())
            scores = np.zeros(n_cand_all, dtype=np.float64)

            # kNN
            if user_id in knn_user_to_idx:
                u_hist = R_bin[knn_user_to_idx[user_id]].indices
                knn_raw  = knn_score_user(u_hist, R_bin_T, knn_norms, cand_knn_cols, shrinkage)
                scores[cand_knn_global] += w_knn * minmax(knn_raw)

            # CBF
            hist_idx = cbf_user_items.get(user_id, [])
            if hist_idx:
                profile  = normalize(np.asarray(X_tfidf[hist_idx].mean(axis=0)))
                cbf_raw  = np.asarray(profile @ X_cand_cbf.T).ravel().astype(np.float64)
                scores[cand_cbf_global] += w_cbf * minmax(cbf_raw)

            # Pop6M
            scores += w_pop6m * pop_norm

            # Mask seen
            seen_idx = [cand_global_map[item] for item in seen if item in cand_global_map]
            if seen_idx:
                scores[seen_idx] = -np.inf

            valid = np.flatnonzero(np.isfinite(scores))
            top   = sorted(valid, key=lambda j: (-scores[j], candidate_ids_all[j]))[:min(10, len(valid))]
            rankings[user_id] = [candidate_ids_all[j] for j in top]

        # Evaluasi
        model_key = f"hybrid_new_ext_{str(w_knn).replace('.','')}" \
                    f"_{str(w_cbf).replace('.','')}" \
                    f"_{str(w_pop6m).replace('.','')}"
        evaluate_rankings(model_key, rankings, train, validation, users, candidates, activity)

        overall_df = pd.read_csv(RESULT_DIR / f"{model_key}_overall_metrics.csv")
        group_df   = pd.read_csv(RESULT_DIR / f"{model_key}_by_activity_group.csv")
        user_df    = pd.read_csv(RESULT_DIR / f"{model_key}_user_metrics.csv")

        overall = {"Recall@10": overall_df["Recall@10"].iloc[0], "NDCG@10": overall_df["NDCG@10"].iloc[0]}
        group   = {row["activity_group"]: {"Recall@10": row["Recall_at_10"], "NDCG@10": row["NDCG_at_10"]}
                   for _, row in group_df.iterrows()}

        log_run(run_id, "hybrid_new",
                {"w_knn": w_knn, "w_cbf": w_cbf, "w_pop6m": w_pop6m},
                overall, group, len(user_df),
                notes=f"Extended grid: kNN={w_knn}, CBF={w_cbf}, Pop={w_pop6m}")

        results.append((w_knn, w_cbf, w_pop6m, overall["Recall@10"], overall["NDCG@10"]))
        print(f"  Recall@10={overall['Recall@10']:.6f}  NDCG@10={overall['NDCG@10']:.6f}")

    # Ringkasan
    print("\n" + "=" * 60)
    print("RINGKASAN SEMUA RUN HYBRID NEW")
    print("=" * 60)
    results_sorted = sorted(results, key=lambda x: x[3], reverse=True)
    for w_knn, w_cbf, w_pop, rec, ndcg in results_sorted[:10]:
        print(f"  kNN={w_knn} CBF={w_cbf} Pop={w_pop}  "
              f"Recall@10={rec:.6f}  NDCG@10={ndcg:.6f}")

    best = results_sorted[0]
    print(f"\n>> TERBAIK: w_knn={best[0]}, w_cbf={best[1]}, w_pop6m={best[2]}")
    print(f"   Recall@10={best[3]:.6f}  NDCG@10={best[4]:.6f}")
    print("\nUpdate config.py HYBRID_NEW_CONFIG dengan nilai di atas jika lebih baik.")
