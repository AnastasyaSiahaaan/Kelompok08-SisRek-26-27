# Pre-freeze Validation Search Space

This plan is fixed before running the pre-freeze experiments. All candidate
ranking and selection use only the warm validation protocol: 11,659 evaluable
users, the 22,753 warm candidates, relevance `rating >= 4`, and removal of
training-seen items from both recommendations and the relevant-item denominator.
Training remains the full 427,957 rows, 54,483 users, and 22,753 items. Seed is
42. No test split is read. All new outputs go to `results/pre_freeze/`.

For every scored configuration, selection uses **NDCG@10 first**, then
Recall@10 as the tie-break. If both are equal, the lexicographically smaller
canonical parameter string wins. Ranking ties are broken by `item_id`.

## MF diagnosis and variants

All variants use the complete training user/item ID universe, `TruncatedSVD`,
`n_iter=7`, seed 42, the same warm candidates, and the same evaluator.
Configurations:

| ID | Matrix values | `n_components` | Normalization |
|---|---|---:|---|
| `ratings_n32` | Mean rating per observed user-item pair; all ratings retained | 32 | None (current baseline) |
| `ratings_n16` | Same full-rating matrix | 16 | None |
| `ratings_n64` | Same full-rating matrix | 64 | None |
| `ratings_n128` | Same full-rating matrix | 128 | None |
| `binary_positive_n32` | 1 for rating >= 4; lower ratings absent | 32 | None |
| `low_ratings_zero_n32` | Rating retained for rating >= 4; lower ratings set to zero | 32 | None |
| `ratings_row_l2_n32` | Same full-rating matrix | 32 | L2 normalize each user row |

These are diagnostic alternatives only. `src/mf_baseline.py` and the official
configuration are not changed. Implicit ALS is not in `requirements.txt`, so
it is not included in this search.

## TF-IDF CBF

The four vectorizer combinations cross with four positive-history aggregation
variants, for 16 configurations:

| Vectorizer ID | `max_features` | `min_df` | `ngram_range` |
|---|---:|---:|---|
| `vocab50_min2_uni` | 50000 | 2 | (1, 1) |
| `vocab100_min2_bi` | 100000 | 2 | (1, 2) |
| `vocab50_min5_bi` | 50000 | 5 | (1, 2) |
| `vocab100_min5_uni` | 100000 | 5 | (1, 1) |

All runs retain `stop_words="english"`, `dtype=np.float32`, the existing text
columns, and the existing per-item TF-IDF normalization. Metadata is fitted
only on `load_items_train_only(train)`.

| Profile ID | Aggregation of positive-history vectors |
|---|---|
| `mean` | Arithmetic mean; no rating weights |
| `sum` | Sum; no rating weights |
| `rating_weighted_mean` | Weighted mean using observed positive ratings (4 or 5) |
| `rating_weighted_sum` | Weighted sum using observed positive ratings (4 or 5) |

Each profile is L2-normalized as in the existing CBF model. Mean and sum
profiles (and weighted mean and weighted sum profiles) differ only by a
positive scalar before this normalization; both are still recorded and run as
separate configurations.

## Hybrid

Use the official MF component and the best MF variant from the MF table (one
component if they resolve to the same configuration), paired with the best CBF
configuration selected above. Try:

- `alpha ∈ {0.1, 0.3, 0.5, 0.7, 0.9}`, where alpha weights MF and `1-alpha`
  weights CBF.
- `minmax`: per-user min-max normalize MF and CBF scores separately, then
  weighted sum as in the current Hybrid.
- `rrf_k60`: reciprocal-rank fusion
  `alpha/(60 + rank_mf) + (1-alpha)/(60 + rank_cbf)`. Each component ranking
  first applies the same seen-item exclusion and `item_id` tie-break.

This is at most 20 grid configurations, plus the old hybrid configuration
(official MF, old CBF parameters/profile, alpha 0.5, min-max) as the comparison
reference if that exact configuration is not already in the grid.

## CP2 Hybrid ablation (specified before execution)

Run exactly four warm-validation configurations to separate the effect of the
selected rating-weighted CBF profile from the selected RRF fusion. Keep the
selected Hybrid's MF component and selected TF-IDF vectorizer fixed; use
`alpha=0.5` for each fusion, with seed 42, the same 22,753 warm candidates,
rating `>= 4` relevance, and training-seen item exclusion:

| CBF profile | Fusion | Parameters |
|---|---|---|
| `mean` | `minmax` | per-user min-max scores, `alpha=0.5` |
| `mean` | `rrf` | reciprocal-rank fusion, `alpha=0.5`, `k=60` |
| `rating_weighted_mean` | `minmax` | per-user min-max scores, `alpha=0.5` |
| `rating_weighted_mean` | `rrf` | reciprocal-rank fusion, `alpha=0.5`, `k=60` |

Log all four attempts in `results/cp2/tuning_log.csv`. Calculate paired
user-level 95% bootstrap intervals (1,000 resamples, seed 42) for Recall@10 and
NDCG@10 differences against `hybrid_old_reference`. This ablation is diagnostic
only and does not change `selected_configurations.json`.

## Paired intervals and Track A

Compare the selected best MF, CBF, and Hybrid configurations with their old
counterparts using 1,000 paired user-level bootstrap resamples, seed 42. For
Track A, use the fixed config groups Low (1–5), Medium (6–8), High (9+), and
1,000 paired user bootstrap resamples per group. Report percentile 95% CIs.
No group-level hypothesis conclusion is part of the output.
