"""
Hyperparameter tuning via validation set.

Protokol:
- Model dilatih HANYA dari data training.
- Setiap kombinasi hyperparameter dievaluasi pada validation.
- Metrik utama: NDCG@10. Tie-breaker: Recall@10.
- Test set tidak disentuh.

Cara menjalankan:
    python src/tune_hyperparameters.py
"""

import sys
from pathlib import Path
import itertools

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

sys.path.insert(0, str(Path(__file__).resolve().parent))

from baseline_common import load_data, evaluate_rankings, RAW_DIR, RESULT_DIR
from config import (
    MF_SEARCH_SPACE,
    TFIDF_SEARCH_SPACE,
    HYBRID_SEARCH_SPACE,
    ITEM_KNN_SEARCH_SPACE,
    POP_RECENCY_SEARCH_SPACE,
    HYBRID_NEW_SEARCH_SPACE,
    RANDOM_SEED,
    make_run_id,
)
from experiment_log import log_run


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_interaction_matrix(train):
    user_ids = train["user_id"].drop_duplicates().tolist()
    item_ids = train["item_id"].drop_duplicates().tolist()
    user_to_idx = {u: i for i, u in enumerate(user_ids)}
    item_to_idx = {item: i for i, item in enumerate(item_ids)}
    pairs = train.groupby(["user_id", "item_id"], as_index=False)["rating"].mean()
    R = coo_matrix(
        (
            pairs["rating"].astype(float).to_numpy(),
            (
                pairs["user_id"].map(user_to_idx).to_numpy(),
                pairs["item_id"].map(item_to_idx).to_numpy(),
            ),
        ),
        shape=(len(user_ids), len(item_ids)),
    ).tocsr()
    return R, user_ids, item_ids, user_to_idx, item_to_idx


def _extract_metrics(model_name):
    overall  = pd.read_csv(RESULT_DIR / f"{model_name}_overall_metrics.csv")
    by_group = pd.read_csv(RESULT_DIR / f"{model_name}_by_activity_group.csv")
    user_df  = pd.read_csv(RESULT_DIR / f"{model_name}_user_metrics.csv")
    overall_dict = {
        "Recall@10": overall["Recall@10"].iloc[0],
        "NDCG@10":   overall["NDCG@10"].iloc[0],
    }
    group_dict = {
        row["activity_group"]: {
            "Recall@10": row["Recall_at_10"],
            "NDCG@10":   row["NDCG_at_10"],
        }
        for _, row in by_group.iterrows()
    }
    return overall_dict, group_dict, len(user_df)


def _best(results, ndcg_idx=2, recall_idx=1):
    """Pilih berdasarkan NDCG@10 tertinggi; Recall@10 sebagai tie-breaker."""
    return max(results, key=lambda x: (x[ndcg_idx], x[recall_idx]))


# ---------------------------------------------------------------------------
# 1. Tuning MF (TruncatedSVD)
# Metrik utama: NDCG@10
# ---------------------------------------------------------------------------

def tune_mf(train, validation, users, candidates, activity):
    print("\n" + "=" * 60)
    print("TUNING: Matrix Factorization (TruncatedSVD)")
    print("Metrik seleksi: NDCG@10 (tie-breaker: Recall@10)")
    print("=" * 60)

    results = []
    R, _, _, user_to_idx, item_to_idx = _build_interaction_matrix(train)

    candidate_ids = [str(i) for i in candidates["item_id"] if str(i) in item_to_idx]
    cand_idx      = np.array([item_to_idx[c] for c in candidate_ids], dtype=int)
    train_seen    = train.groupby("user_id")["item_id"].apply(set).to_dict()
    evaluable     = users["user_id"].astype(str).tolist()

    for n_comp in MF_SEARCH_SPACE["n_components"]:
        run_id = make_run_id("mf", {"components": n_comp})
        print(f"\n  Run: {run_id}")

        actual_n = min(n_comp, min(R.shape) - 1)
        model = TruncatedSVD(n_components=actual_n, n_iter=7, random_state=RANDOM_SEED)
        U = model.fit_transform(R)
        V = model.components_.T
        cand_V = V[cand_idx]
        cand_pos = {item: pos for pos, item in enumerate(candidate_ids)}

        rankings = {}
        for uid in evaluable:
            if uid not in user_to_idx:
                rankings[uid] = []; continue
            sc = U[user_to_idx[uid]] @ cand_V.T
            seen_pos = [cand_pos[i] for i in train_seen.get(uid, set()) if i in cand_pos]
            sc[seen_pos] = -np.inf
            valid = np.flatnonzero(np.isfinite(sc))
            k = min(10, len(valid))
            if k == 0:
                rankings[uid] = []; continue
            top = valid[np.argpartition(sc[valid], -k)[-k:]]
            top = sorted(top, key=lambda p: (-sc[p], candidate_ids[p]))
            rankings[uid] = [candidate_ids[p] for p in top]

        key = f"mf_tune_{n_comp}"
        evaluate_rankings(key, rankings, train, validation, users, candidates, activity)
        overall, group, n_users = _extract_metrics(key)
        log_run(run_id, "mf", {"n_components": n_comp}, overall, group, n_users)
        results.append((n_comp, overall["Recall@10"], overall["NDCG@10"]))
        print(f"  Recall@10={overall['Recall@10']:.4f}  NDCG@10={overall['NDCG@10']:.4f}")

    best = _best(results)
    print(f"\n  >> MF terbaik: n_components={best[0]}  NDCG@10={best[2]:.4f}  Recall@10={best[1]:.4f}")
    return best[0]


# ---------------------------------------------------------------------------
# 2. Tuning TF-IDF CBF
# Metrik utama: NDCG@10
# ---------------------------------------------------------------------------

def tune_tfidf(train, validation, users, candidates, activity):
    print("\n" + "=" * 60)
    print("TUNING: TF-IDF CBF")
    print("Metrik seleksi: NDCG@10 (tie-breaker: Recall@10)")
    print("=" * 60)

    results = []
    items = pd.read_csv(RAW_DIR / "items.csv", dtype={"item_id": str})
    text_cols = [c for c in ["title", "main_category", "categories", "features",
                              "description", "content_text_basic"] if c in items.columns]
    items["combined_text"] = items[text_cols].fillna("").astype(str).agg(" ".join, axis=1)
    items = items.drop_duplicates("item_id").reset_index(drop=True)

    positive_train = train[train["rating"] >= 4]
    user_items  = positive_train.groupby("user_id")["item_id"].apply(list).to_dict()
    train_seen  = train.groupby("user_id")["item_id"].apply(set).to_dict()

    for max_feat in TFIDF_SEARCH_SPACE["max_features"]:
        run_id = make_run_id("tfidf_cbf", {"maxfeat": max_feat})
        print(f"\n  Run: {run_id}")

        vectorizer = TfidfVectorizer(
            max_features=max_feat, stop_words="english",
            min_df=2, ngram_range=(1, 2), dtype=np.float32,
        )
        X = vectorizer.fit_transform(items["combined_text"])
        item_to_idx = {item: i for i, item in enumerate(items["item_id"])}

        candidate_ids  = [str(i) for i in candidates["item_id"] if str(i) in item_to_idx]
        candidate_mat  = X[np.array([item_to_idx[c] for c in candidate_ids], dtype=int)]

        rankings = {}
        for uid in users["user_id"].astype(str):
            hist = [item_to_idx[i] for i in user_items.get(uid, []) if i in item_to_idx]
            seen = train_seen.get(uid, set())
            if not hist:
                rankings[uid] = []; continue
            profile = normalize(np.asarray(X[hist].mean(axis=0)))
            sc      = np.asarray(profile @ candidate_mat.T).ravel()
            order   = np.lexsort((np.array(candidate_ids, dtype=object), -sc))
            recs = [candidate_ids[p] for p in order if candidate_ids[p] not in seen][:10]
            rankings[uid] = recs

        key = f"tfidf_tune_{max_feat}"
        evaluate_rankings(key, rankings, train, validation, users, candidates, activity)
        overall, group, n_users = _extract_metrics(key)
        log_run(run_id, "tfidf_cbf", {"max_features": max_feat}, overall, group, n_users)
        results.append((max_feat, overall["Recall@10"], overall["NDCG@10"]))
        print(f"  Recall@10={overall['Recall@10']:.4f}  NDCG@10={overall['NDCG@10']:.4f}")

    best = _best(results)
    print(f"\n  >> TF-IDF terbaik: max_features={best[0]}  NDCG@10={best[2]:.4f}  Recall@10={best[1]:.4f}")
    return best[0]


# ---------------------------------------------------------------------------
# 3. Tuning Hybrid Klasik (MF + CBF)
# Metrik utama: NDCG@10
# ---------------------------------------------------------------------------

def tune_hybrid(train, validation, users, candidates, activity, best_mf_n, best_tfidf_feat):
    print("\n" + "=" * 60)
    print("TUNING: Hybrid Klasik (MF + TF-IDF CBF)")
    print("Metrik seleksi: NDCG@10 (tie-breaker: Recall@10)")
    print("=" * 60)

    R, _, _, user_to_idx, item_to_idx = _build_interaction_matrix(train)
    actual_n  = min(best_mf_n, min(R.shape) - 1)
    mf_model  = TruncatedSVD(n_components=actual_n, n_iter=7, random_state=RANDOM_SEED)
    U = mf_model.fit_transform(R)
    V = mf_model.components_.T

    items = pd.read_csv(RAW_DIR / "items.csv", dtype={"item_id": str})
    text_cols = [c for c in ["title", "main_category", "categories", "features",
                              "description", "content_text_basic"] if c in items.columns]
    items["combined_text"] = items[text_cols].fillna("").astype(str).agg(" ".join, axis=1)
    items = items.drop_duplicates("item_id").reset_index(drop=True)

    vectorizer = TfidfVectorizer(
        max_features=best_tfidf_feat, stop_words="english",
        min_df=2, ngram_range=(1, 2), dtype=np.float32,
    )
    X = vectorizer.fit_transform(items["combined_text"])
    item_text_idx = {item: i for i, item in enumerate(items["item_id"])}

    candidate_ids = [str(i) for i in candidates["item_id"]
                     if str(i) in item_to_idx and str(i) in item_text_idx]
    cand_mf   = V[np.array([item_to_idx[c] for c in candidate_ids], dtype=int)]
    cand_text = X[np.array([item_text_idx[c] for c in candidate_ids], dtype=int)]

    train_seen    = train.groupby("user_id")["item_id"].apply(set).to_dict()
    positive_hist = train[train["rating"] >= 4].groupby("user_id")["item_id"].apply(list).to_dict()

    def minmax(sc):
        lo, hi = sc.min(), sc.max()
        return np.zeros_like(sc, dtype=float) if hi == lo else (sc - lo) / (hi - lo)

    results = []
    for alpha in HYBRID_SEARCH_SPACE["alpha"]:
        run_id = make_run_id("hybrid", {"alpha": alpha})
        print(f"\n  Run: {run_id}  (alpha={alpha})")

        rankings = {}
        for uid in users["user_id"].astype(str):
            seen = train_seen.get(uid, set())
            mf_sc = U[user_to_idx[uid]] @ cand_mf.T if uid in user_to_idx else np.zeros(len(candidate_ids))
            hist  = [item_text_idx[i] for i in positive_hist.get(uid, []) if i in item_text_idx]
            cbf_sc = (normalize(np.asarray(X[hist].mean(axis=0))) @ cand_text.T).ravel() \
                     if hist else np.zeros(len(candidate_ids))

            hybrid = alpha * minmax(mf_sc) + (1 - alpha) * minmax(cbf_sc)
            hybrid[[i for i, item in enumerate(candidate_ids) if item in seen]] = -np.inf

            valid = np.flatnonzero(np.isfinite(hybrid))
            top   = sorted(valid, key=lambda i: (-hybrid[i], candidate_ids[i]))[:min(10, len(valid))]
            rankings[uid] = [candidate_ids[i] for i in top]

        alpha_str = str(alpha).replace(".", "")
        key = f"hybrid_tune_a{alpha_str.zfill(2)}"
        evaluate_rankings(key, rankings, train, validation, users, candidates, activity)
        overall, group, n_users = _extract_metrics(key)
        log_run(run_id, "hybrid", {"alpha": alpha, "mf_n": best_mf_n, "tfidf_feat": best_tfidf_feat},
                overall, group, n_users)
        results.append((alpha, overall["Recall@10"], overall["NDCG@10"]))
        print(f"  Recall@10={overall['Recall@10']:.4f}  NDCG@10={overall['NDCG@10']:.4f}")

    best = _best(results)
    print(f"\n  >> Hybrid terbaik: alpha={best[0]}  NDCG@10={best[2]:.4f}  Recall@10={best[1]:.4f}")
    return best[0]


# ---------------------------------------------------------------------------
# 4. Tuning Item-kNN
# Metrik utama: NDCG@10
# ---------------------------------------------------------------------------

def tune_item_knn(train, validation, users, candidates, activity):
    from scipy.sparse import csr_matrix

    print("\n" + "=" * 60)
    print("TUNING: Item-kNN (shrinkage)")
    print("Metrik seleksi: NDCG@10 (tie-breaker: Recall@10)")
    print("=" * 60)

    pos_threshold = 4
    positive = train[train["rating"] >= pos_threshold].copy()
    positive = positive.drop_duplicates(["user_id", "item_id"])
    u_ids = positive["user_id"].unique().tolist()
    i_ids = positive["item_id"].unique().tolist()
    u2i = {u: i for i, u in enumerate(u_ids)}
    i2i = {item: i for i, item in enumerate(i_ids)}

    R_bin = csr_matrix(
        (np.ones(len(positive)), (positive["user_id"].map(u2i), positive["item_id"].map(i2i))),
        shape=(len(u_ids), len(i_ids)),
    )
    R_bin_T = R_bin.T.tocsr()
    norms = np.asarray(np.sqrt(R_bin.power(2).sum(axis=0))).ravel().astype(np.float32)

    cand_ids  = [str(i) for i in candidates["item_id"] if str(i) in i2i]
    cand_cols = np.array([i2i[c] for c in cand_ids], dtype=np.int32)
    train_seen = train.groupby("user_id")["item_id"].apply(set).to_dict()
    evaluable  = users["user_id"].astype(str).tolist()

    results = []
    for shrinkage in ITEM_KNN_SEARCH_SPACE["shrinkage"]:
        run_id = make_run_id("item_knn", {"shrinkage": shrinkage})
        print(f"\n  Run: {run_id}")

        rankings = {}
        for uid in evaluable:
            seen = train_seen.get(uid, set())
            if uid in u2i:
                u_hist = R_bin[u2i[uid]].indices
                if len(u_hist) > 0:
                    R_hist = R_bin_T[u_hist, :]
                    R_cand = R_bin_T[cand_cols, :]
                    C_sub  = R_hist.dot(R_cand.T).toarray().astype(np.float64)
                    denom  = norms[u_hist][:, None] * norms[cand_cols][None, :] + shrinkage
                    sc     = (C_sub / denom).sum(axis=0).astype(np.float32)
                else:
                    sc = np.zeros(len(cand_ids), dtype=np.float32)
            else:
                sc = np.zeros(len(cand_ids), dtype=np.float32)

            for j, item in enumerate(cand_ids):
                if item in seen:
                    sc[j] = -np.inf
            valid = np.flatnonzero(np.isfinite(sc))
            top   = sorted(valid, key=lambda j: (-sc[j], cand_ids[j]))[:min(10, len(valid))]
            rankings[uid] = [cand_ids[j] for j in top]

        key = f"knn_tune_{shrinkage}"
        evaluate_rankings(key, rankings, train, validation, users, candidates, activity)
        overall, group, n_users = _extract_metrics(key)
        log_run(run_id, "item_knn", {"shrinkage": shrinkage}, overall, group, n_users)
        results.append((shrinkage, overall["Recall@10"], overall["NDCG@10"]))
        print(f"  Recall@10={overall['Recall@10']:.4f}  NDCG@10={overall['NDCG@10']:.4f}")

    best = _best(results)
    print(f"\n  >> kNN terbaik: shrinkage={best[0]}  NDCG@10={best[2]:.4f}  Recall@10={best[1]:.4f}")
    return best[0]


# ---------------------------------------------------------------------------
# 5. Tuning Popularity Recency
# Metrik utama: NDCG@10
# ---------------------------------------------------------------------------

def tune_pop_recency(train, validation, users, candidates, activity):
    print("\n" + "=" * 60)
    print("TUNING: Popularity Recency (window_days)")
    print("Metrik seleksi: NDCG@10 (tie-breaker: Recall@10)")
    print("=" * 60)

    pos_threshold = 4
    positive = train[train["rating"] >= pos_threshold].copy()
    ts = positive["timestamp"].astype(float)
    if ts.max() > 1e11:
        ts = ts / 1000.0
    positive = positive.copy()
    positive["_ts"] = ts
    max_ts = ts.max()

    results = []
    for window_days in POP_RECENCY_SEARCH_SPACE["window_days"]:
        run_id = make_run_id("popularity_recency", {"window_days": window_days})
        print(f"\n  Run: {run_id}")

        cutoff = max_ts - window_days * 24 * 3600
        recent = positive[positive["_ts"] >= cutoff]
        pop = (
            recent.groupby("item_id").size()
            .reindex(candidates["item_id"].astype(str), fill_value=0)
            .sort_values(ascending=False)
        )
        top_items = pop.index.tolist()
        rankings  = {str(uid): top_items for uid in users["user_id"].astype(str)}

        key = f"pop_recency_tune_{window_days}"
        evaluate_rankings(key, rankings, train, validation, users, candidates, activity)
        overall, group, n_users = _extract_metrics(key)
        log_run(run_id, "popularity_recency", {"window_days": window_days}, overall, group, n_users)
        results.append((window_days, overall["Recall@10"], overall["NDCG@10"]))
        print(f"  Recall@10={overall['Recall@10']:.4f}  NDCG@10={overall['NDCG@10']:.4f}")

    best = _best(results)
    print(f"\n  >> Pop Recency terbaik: window_days={best[0]}  NDCG@10={best[2]:.4f}  Recall@10={best[1]:.4f}")
    return best[0]


# ---------------------------------------------------------------------------
# 6. Tuning Hybrid Baru (kNN + CBF + Pop6M)
# Bobot harus berjumlah 1.0. Metrik utama: NDCG@10
# ---------------------------------------------------------------------------

def tune_hybrid_new(train, validation, users, candidates, activity,
                    best_shrinkage, best_tfidf_feat, best_window_days):
    from scipy.sparse import csr_matrix

    print("\n" + "=" * 60)
    print("TUNING: Hybrid Baru (kNN + CBF + Pop6M)")
    print("Syarat: w_knn + w_cbf + w_pop6m = 1.0")
    print("Metrik seleksi: NDCG@10 (tie-breaker: Recall@10)")
    print("=" * 60)

    pos_threshold = 4

    # Build Pop6M
    positive = train[train["rating"] >= pos_threshold].copy()
    ts = positive["timestamp"].astype(float)
    if ts.max() > 1e11:
        ts = ts / 1000.0
    positive["_ts"] = ts
    cutoff = ts.max() - best_window_days * 24 * 3600
    recent = positive[positive["_ts"] >= cutoff]
    pop_counts = recent.groupby("item_id").size().to_dict()

    cand_all = candidates["item_id"].astype(str).tolist()
    pop_val  = np.array([pop_counts.get(c, 0) for c in cand_all], dtype=np.float64)
    lo, hi   = pop_val.min(), pop_val.max()
    pop_norm = (pop_val - lo) / (hi - lo) if hi > lo else np.zeros(len(cand_all))
    cand_map = {item: i for i, item in enumerate(cand_all)}

    # Build kNN
    pos_df = train[train["rating"] >= pos_threshold].copy().drop_duplicates(["user_id", "item_id"])
    u_ids  = pos_df["user_id"].unique().tolist()
    i_ids  = pos_df["item_id"].unique().tolist()
    u2i    = {u: i for i, u in enumerate(u_ids)}
    i2i    = {item: i for i, item in enumerate(i_ids)}
    R_bin  = csr_matrix(
        (np.ones(len(pos_df)), (pos_df["user_id"].map(u2i), pos_df["item_id"].map(i2i))),
        shape=(len(u_ids), len(i_ids)),
    )
    R_bin_T = R_bin.T.tocsr()
    norms   = np.asarray(np.sqrt(R_bin.power(2).sum(axis=0))).ravel().astype(np.float32)
    cand_knn_ids  = [c for c in cand_all if c in i2i]
    cand_knn_cols = np.array([i2i[c] for c in cand_knn_ids], dtype=np.int32)
    cand_knn_glob = np.array([cand_map[c] for c in cand_knn_ids], dtype=np.int32)

    # Build TF-IDF
    items_df = pd.read_csv(RAW_DIR / "items.csv", dtype={"item_id": str})
    text_cols = [c for c in ["title", "main_category", "categories", "features",
                              "description", "content_text_basic"] if c in items_df.columns]
    items_df["combined_text"] = items_df[text_cols].fillna("").astype(str).agg(" ".join, axis=1)
    items_df = items_df.drop_duplicates("item_id").reset_index(drop=True)
    vectorizer = TfidfVectorizer(
        max_features=best_tfidf_feat, stop_words="english",
        min_df=2, ngram_range=(1, 2), dtype=np.float32,
    )
    X = vectorizer.fit_transform(items_df["combined_text"])
    cbf_i2i = {item: i for i, item in enumerate(items_df["item_id"])}
    pos_cbf = train[train["rating"] >= pos_threshold].copy()
    cbf_hist = (
        pos_cbf.groupby("user_id")["item_id"]
        .apply(lambda s: [cbf_i2i[i] for i in s if i in cbf_i2i])
        .to_dict()
    )
    cand_cbf_ids  = [c for c in cand_all if c in cbf_i2i]
    cand_cbf_idx  = np.array([cbf_i2i[c] for c in cand_cbf_ids], dtype=np.int32)
    cand_cbf_glob = np.array([cand_map[c] for c in cand_cbf_ids], dtype=np.int32)
    X_cand_cbf    = X[cand_cbf_idx]

    train_seen = train.groupby("user_id")["item_id"].apply(set).to_dict()
    evaluable  = users["user_id"].astype(str).tolist()
    n_cand     = len(cand_all)

    def minmax(sc):
        lo, hi = sc.min(), sc.max()
        return np.zeros_like(sc, dtype=np.float64) if hi == lo else (sc - lo) / (hi - lo)

    # Grid — hanya kombinasi yang jumlahnya 1.0
    grid = [
        (wk, wc, wp)
        for wk, wc, wp in itertools.product(
            HYBRID_NEW_SEARCH_SPACE["w_knn"],
            HYBRID_NEW_SEARCH_SPACE["w_cbf"],
            HYBRID_NEW_SEARCH_SPACE["w_pop6m"],
        )
        if np.isclose(wk + wc + wp, 1.0)
    ]
    print(f"  Kombinasi valid (jumlah bobot = 1.0): {len(grid)}")

    results = []
    for w_knn, w_cbf, w_pop in grid:
        run_id = make_run_id("hybrid_new", {"wknn": w_knn, "wcbf": w_cbf, "wpop": w_pop})
        print(f"\n  Run: {run_id}  (kNN={w_knn}, CBF={w_cbf}, Pop={w_pop})")

        rankings = {}
        for uid in evaluable:
            seen   = train_seen.get(uid, set())
            scores = np.zeros(n_cand, dtype=np.float64)

            # kNN
            if uid in u2i:
                u_hist = R_bin[u2i[uid]].indices
                if len(u_hist) > 0:
                    R_hist = R_bin_T[u_hist, :]
                    R_cand = R_bin_T[cand_knn_cols, :]
                    C_sub  = R_hist.dot(R_cand.T).toarray().astype(np.float64)
                    denom  = norms[u_hist][:, None] * norms[cand_knn_cols][None, :] + best_shrinkage
                    knn_sc = (C_sub / denom).sum(axis=0).astype(np.float32)
                    scores[cand_knn_glob] += w_knn * minmax(knn_sc)

            # CBF
            hist = cbf_hist.get(uid, [])
            if hist:
                profile = normalize(np.asarray(X[hist].mean(axis=0)))
                cbf_sc  = np.asarray(profile @ X_cand_cbf.T).ravel().astype(np.float64)
                scores[cand_cbf_glob] += w_cbf * minmax(cbf_sc)

            # Pop6M
            scores += w_pop * pop_norm

            # Mask seen
            seen_idx = [cand_map[i] for i in seen if i in cand_map]
            if seen_idx:
                scores[seen_idx] = -np.inf

            valid = np.flatnonzero(np.isfinite(scores))
            top   = sorted(valid, key=lambda j: (-scores[j], cand_all[j]))[:min(10, len(valid))]
            rankings[uid] = [cand_all[j] for j in top]

        wk_str = str(w_knn).replace(".", "")
        wc_str = str(w_cbf).replace(".", "")
        wp_str = str(w_pop).replace(".", "")
        key    = f"hn_tune_{wk_str}_{wc_str}_{wp_str}"
        evaluate_rankings(key, rankings, train, validation, users, candidates, activity)
        overall, group, n_users = _extract_metrics(key)
        log_run(run_id, "hybrid_new",
                {"w_knn": w_knn, "w_cbf": w_cbf, "w_pop6m": w_pop,
                 "shrinkage": best_shrinkage, "tfidf_feat": best_tfidf_feat,
                 "window_days": best_window_days},
                overall, group, n_users)
        results.append((w_knn, w_cbf, w_pop, overall["Recall@10"], overall["NDCG@10"]))
        print(f"  Recall@10={overall['Recall@10']:.4f}  NDCG@10={overall['NDCG@10']:.4f}")

    best = max(results, key=lambda x: (x[4], x[3]))  # NDCG lalu Recall
    print(f"\n  >> Hybrid Baru terbaik: kNN={best[0]}, CBF={best[1]}, Pop={best[2]}"
          f"  NDCG@10={best[4]:.4f}  Recall@10={best[3]:.4f}")
    return best[0], best[1], best[2]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Memuat data...")
    train, validation, users, candidates, activity = load_data()
    train = train.copy()
    train["user_id"] = train["user_id"].astype(str)
    train["item_id"] = train["item_id"].astype(str)

    best_mf_n        = tune_mf(train, validation, users, candidates, activity)
    best_tfidf_feat  = tune_tfidf(train, validation, users, candidates, activity)
    best_alpha       = tune_hybrid(train, validation, users, candidates, activity, best_mf_n, best_tfidf_feat)
    best_shrinkage   = tune_item_knn(train, validation, users, candidates, activity)
    best_window      = tune_pop_recency(train, validation, users, candidates, activity)
    best_wk, best_wc, best_wp = tune_hybrid_new(
        train, validation, users, candidates, activity,
        best_shrinkage, best_tfidf_feat, best_window,
    )

    print("\n" + "=" * 60)
    print("HASIL TUNING — Update config.py dengan nilai berikut:")
    print("=" * 60)
    print(f'  MF_CONFIG["n_components"]        = {best_mf_n}')
    print(f'  TFIDF_CONFIG["max_features"]     = {best_tfidf_feat}')
    print(f'  HYBRID_CONFIG["alpha"]           = {best_alpha}')
    print(f'  ITEM_KNN_CONFIG["shrinkage"]     = {best_shrinkage}')
    print(f'  POP_RECENCY_CONFIG["window_days"]= {best_window}')
    print(f'  HYBRID_NEW_CONFIG                = w_knn={best_wk}, w_cbf={best_wc}, w_pop6m={best_wp}')
    print("\nLog lengkap: results/experiment_log.csv")
