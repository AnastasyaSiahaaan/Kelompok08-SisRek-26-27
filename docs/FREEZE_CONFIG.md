# Freeze Configuration

Generated from `results/cp2/selected_configurations.json` by `scripts/export_freeze_config.py`.

## Selected models and parameters

- **MF:** `ratings_row_l2_n32`
```json
{
  "configuration": "ratings_row_l2_n32",
  "n_components": 32,
  "n_iter": 7,
  "random_state": 42,
  "representation": "full ratings; user rows L2 normalized"
}
```
- **TF-IDF CBF:** `cbf_vocab100_min2_bi_rating_weighted_mean`
```json
{
  "max_features": 100000,
  "min_df": 2,
  "ngram_range": [
    1,
    2
  ],
  "profile": "rating_weighted_mean",
  "seed": 42,
  "stop_words": "english",
  "text_columns": [
    "title",
    "main_category",
    "categories",
    "features",
    "description",
    "content_text_basic"
  ]
}
```
- **Hybrid:** `hybrid_mf_official_alpha_0p5_fusion_rrf_k60`
```json
{
  "alpha": 0.5,
  "cbf_component": "cbf_vocab100_min2_bi_rating_weighted_mean",
  "configuration": "hybrid_mf_official_alpha_0p5_fusion_rrf_k60",
  "fusion": "rrf_k60",
  "mf_component": "official",
  "rrf_k": 60
}
```
- **Reported standalone MF baseline:** `ratings_row_l2_n32`.
- **Hybrid MF component:** `official` (official/original MF); this differs from the reported standalone L2 MF baseline.
- **Hybrid selection basis:** selected using warm validation, following `NDCG@10, then Recall@10, then configuration name`.
- **Matched Hybrid component comparison on warm validation (metrics from `hybrid_variant_results.csv`):**

| MF component | Configuration | Recall@10 | NDCG@10 |
|---|---|---:|---:|
| `official` | `hybrid_mf_official_alpha_0p5_fusion_rrf_k60` | 0.017408948265304466 | 0.010388949799151994 |
| `best_ratings_row_l2_n32` | `hybrid_mf_best_ratings_row_l2_n32_alpha_0p5_fusion_rrf_k60` | 0.01639897970987747 | 0.010230062312798473 |

- **Item-kNN shrinkage:** `500`
- **Item-kNN role:** additional collaborative-filtering comparison; MF is the primary collaborative baseline.

## Runtime and protocol

- **Seed:** 42
- **Runtime/packages:** `{"Python": "3.13.7", "numpy": "2.4.2", "pandas": "3.0.0", "scikit-learn": "1.8.0", "scipy": "1.17.0"}`
- **Activity groups:** Low: <= 5; Medium: 6-8; High: >= 9
- **Relevance:** validation rating >= 4
- **Cutoff:** K=10
- **Candidate universe:** 22,753 warm items; training-seen items are excluded.
- **Evaluable users:** 11,659 warm-validation users.

## Input SHA-256

| File | SHA-256 |
|---|---|
| `data/raw/interactions_train.csv` | `0ced9279cd038166e145e9aaee398ac179e7c8c4e2b3a37a09d272b055909629` |
| `data/supporting/interactions_validation_warm.csv` | `188b8cc0f8a3c37a6349c9124f4ac03ac7a2c872f8dae3c96de96bfebf6df2ef` |
| `data/raw/candidate_items_warm.csv` | `05f309f5c2f4693292e0a4eaba258b03454783af8f27b518d9087463430bb651` |
| `data/supporting/evaluable_users_validation_warm.csv` | `eb5bc75767cec0f1794f9d93f05660bf010ed44b189c6c56eec132e1ba42499c` |
| `data/raw/items.csv` | `18f0dfd34d8ab4eb4e9dfbe05ca63f843e6ea5cd2ace0f7d04ec3c18f35d83a7` |

## Git provenance

- **Commit:** `d4c56eb2bdbc03c510820e1c6ed7d94eeeb73391`
- **Working tree:** **clean**
