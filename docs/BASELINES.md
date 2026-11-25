# Baseline Implementations

This note describes the implemented warm-candidate baselines. Training input is
`data/raw/interactions_train.csv`; the shared loader asserts **427,957 rows,
54,483 users, and 22,753 items** before model execution. The loader also reads
warm-validation rows for evaluation, the warm candidate list, and training
activity groups. The baseline fit steps below use training interactions only;
validation is used for evaluation/model selection, never as a fit matrix.
The loader and shape assertion are in
[baseline_common.py](../src/baseline_common.py#L19-L70).

Shared IDs and evaluator:

- Training columns used by models: `user_id`, `item_id`, and `rating`.
- Warm candidates: 22,753 unique `item_id`s from `candidate_items_warm.csv`.
  The shared metadata loader verifies that this set equals the training item
  IDs ([baseline_common.py](../src/baseline_common.py#L73-L107)).
- Activity groups are based on training interactions: Low 1–5, Medium 6–8,
  High 9+ ([config.py](../src/config.py#L14-L16),
  [baseline_common.py](../src/baseline_common.py#L110-L128)).
- Before evaluation, seen items are removed from recommendations and from the
  validation relevant-item denominator. The evaluator then retains warm
  candidates and at most 10 unique items
  ([baseline_common.py](../src/baseline_common.py#L225-L300)).
- `load_data()` loads `interactions_validation_warm.csv` separately for
  evaluation. No baseline reads the full validation split or a test split for
  fitting ([baseline_common.py](../src/baseline_common.py#L42-L70)).

## Summary

| Model | Input | Representation | Parameters | Score / ranking |
|---|---|---|---|---|
| Popularity | Training rows with `rating >= 4`; 367,558 positive rows, 54,036 users, 22,672 positive-rated items; 22,753 candidates | Positive interaction count per item; no user-item matrix | `positive_threshold=4` | Count descending, then `item_id` ascending; shared evaluator removes seen items |
| MF | All 427,957 training rows; 54,483 users, 22,753 items | Sparse 54,483 × 22,753 user-item matrix of mean ratings; TruncatedSVD user/item factors, 32 dimensions | `n_components=32`, `n_iter=7`, `random_state=42` | Dot product `uᵀv`; exclude seen items; final selected items sorted by score descending then `item_id` |
| Item-kNN | Positive rows `rating >= 4`; 367,558 unique positive pairs, 54,036 users, 22,672 items; 22,753 candidates | Binary CSR matrix 54,036 × 22,672; 367,558 nonzeros | `positive_threshold=4`, `shrinkage=500` | Sum of shrinkage-adjusted item cosine similarities from positive history; missing-matrix candidates score zero |
| TF-IDF CBF | 427,957 training interactions for histories; 22,753 training-item metadata documents; 54,036 users with positive rows, 22,672 positive-rated items | Item TF-IDF matrix, 22,753 documents × at most 100,000 terms; user profile is the mean of positive-history vectors | `max_features=100000`, `ngram_range=(1, 2)`, `stop_words="english"`, `min_df=2`, `positive_threshold=4`, `dtype=np.float32` | Cosine similarity between normalized user profile and candidate vectors; descending score, then `item_id` |
| Hybrid | Full-rating MF input plus positive-history TF-IDF input; same 54,483 × 22,753 MF dimensions and 22,753 item documents | MF factors and TF-IDF item vectors | MF and TF-IDF parameters above; `alpha=0.5`, `normalization="minmax"` | `0.5 × minmax(MF) + 0.5 × minmax(CBF)` per user; exclude seen items; score descending, then `item_id` |

## Popularity

The implementation filters training rows at `rating >= 4`, counts rows per
`item_id`, fills candidates without positive interactions with zero, and sorts
by positive count descending and `item_id` ascending. It does not construct a
user-item matrix. The number of positive rows and their unique user/item counts
were checked directly from the training file. The parameter is
`POPULARITY_CONFIG["positive_threshold"] = 4`; the config comment defines this
as the minimum rating treated as positive. Sources:
[config.py](../src/config.py#L21-L25),
[popularity_baseline.py](../src/popularity_baseline.py#L14-L38).

The model initially produces a shared item order. The common evaluator removes
all items seen by each user, then evaluates the remaining warm candidates.
Source: [popularity_baseline.py](../src/popularity_baseline.py#L45-L60).

## Matrix Factorization (MF)

All training rows are grouped by `(user_id, item_id)` and the mean rating is
stored in a sparse matrix with shape **54,483 × 22,753**. The training file has
no duplicate user-item pairs, so this grouping does not reduce its row count.
The code fits `TruncatedSVD`, then scores candidate item factors with the user
factor dot product. It masks seen items with `-inf`, preselects up to 10 using
`argpartition`, and orders the selected items by descending score and then
`item_id`. Sources:
[mf_baseline.py](../src/mf_baseline.py#L25-L55),
[mf_baseline.py](../src/mf_baseline.py#L57-L79),
[mf_baseline.py](../src/mf_baseline.py#L117-L160).

`MF_CONFIG` is `n_components=32`, `n_iter=7`, `random_state=42`, and
`positive_threshold=4`. The MF code uses **all ratings**; it does not apply the
`positive_threshold` field. The config comments identify the search space
`[8, 16, 32, 64]` and 32 as the selected value
([config.py](../src/config.py#L27-L37),
[config.py](../src/config.py#L61-L65)).

## Item-kNN

The model filters to `rating >= 4` and constructs a binary matrix. Its observed
shape is **54,036 × 22,672**, with **367,558 nonzeros**. The positive user-item
pairs are deduplicated in code; the training data audit found zero duplicate
pairs. Similarity and user scoring are:

```text
sim(i, j) = C[i, j] / (norm[i] * norm[j] + shrinkage)
score(u, c) = Σ(j in positive_history(u)) sim(j, c)
```

The score is calculated from positive co-occurrences without materializing the
full similarity matrix. The full **22,753** warm candidate list is ranked.
The 81 candidates without positive-matrix columns receive score zero; seen
items are masked, and ties are resolved by `item_id`. Sources:
[item_knn_baseline.py](../src/item_knn_baseline.py#L25-L47),
[item_knn_baseline.py](../src/item_knn_baseline.py#L62-L98),
[item_knn_baseline.py](../src/item_knn_baseline.py#L176-L250).

The baseline uses `positive_threshold=4` and `shrinkage=500`
([config.py](../src/config.py#L102-L110)). Config comments say shrinkage is
validation-selected; the search-space comment lists NDCG's best value as 2000
and Recall's as 500, while a nearby explanatory comment lists only
`{100, 300, 500}` as the selection set
([config.py](../src/config.py#L75-L77),
[config.py](../src/config.py#L106-L110)). The exact historical selection
procedure beyond those comments is **tidak dapat diverifikasi** from the code.

## TF-IDF Content-Based Filtering

Metadata is restricted to training item IDs and checked against the candidate
set before fitting. The six text columns are included when present:
`title`, `main_category`, `categories`, `features`, `description`, and
`content_text_basic`. Nulls become empty strings; columns are concatenated with
spaces. The vectorizer's explicit arguments are
`max_features=100000`, `stop_words="english"`, `min_df=2`,
`ngram_range=(1, 2)`, and `dtype=np.float32`. With pinned scikit-learn 1.8.0,
other constructor defaults are `input="content"`, `encoding="utf-8"`,
`decode_error="strict"`, `strip_accents=None`, `lowercase=True`,
`preprocessor=None`, `tokenizer=None`, `analyzer="word"`,
`token_pattern=r"(?u)\b\w\w+\b"`, `max_df=1.0`, `vocabulary=None`,
`binary=False`, `norm="l2"`, `use_idf=True`, `smooth_idf=True`, and
`sublinear_tf=False`. The version is pinned in
[requirements.txt](../requirements.txt#L1-L9). Sources:
[baseline_common.py](../src/baseline_common.py#L73-L107),
[tfidf_cbf_baseline.py](../src/tfidf_cbf_baseline.py#L25-L76).

The implementation creates positive user histories with `rating >= 4`. A user
profile is the mean TF-IDF vector of those items, normalized before comparison
with candidate vectors; the resulting dot product is cosine similarity.
Recommendations are ordered by score descending, then `item_id`. Users without
a positive history receive no TF-IDF recommendations. `TFIDF_CONFIG` sets
`max_features=100000`, `ngram_range=(1, 2)`, `stop_words="english"`, `min_df=2`,
and `positive_threshold=4`; the config comment states that max-features was
chosen from the validation search space `[50000, 100000]`. The implementation
currently spells the history threshold as the literal `4` rather than reading
the config field. Sources:
[config.py](../src/config.py#L39-L49),
[config.py](../src/config.py#L67-L69),
[tfidf_cbf_baseline.py](../src/tfidf_cbf_baseline.py#L81-L105),
[tfidf_cbf_baseline.py](../src/tfidf_cbf_baseline.py#L126-L163).

## Hybrid (MF + TF-IDF CBF)

Hybrid independently builds the full-rating MF matrix and training-item
TF-IDF matrix described above. Its candidate set is the intersection of items
present in both representations; the train-only metadata and warm-candidate
assertions make this the same **22,753-item** warm universe. It forms MF and
CBF scores per user, min-max normalizes each component independently, then
combines them as:

```text
hybrid_score = alpha * minmax(MF_score) + (1 - alpha) * minmax(CBF_score)
```

The configured values are `alpha=0.5` and `normalization="minmax"`; the search
space is `[0.3, 0.5, 0.7]`, and the config marks 0.5 as selected
([config.py](../src/config.py#L51-L58),
[config.py](../src/config.py#L71-L73)). The source masks seen items with
`-inf`, and sorts by score descending then `item_id`. When all component scores
are equal, the implementation returns zeros for that component's normalized
scores. Its TF-IDF vectorizer uses the same explicit and default arguments
documented in the preceding section. Sources:
[hybrid_baseline.py](../src/hybrid_baseline.py#L34-L80),
[hybrid_baseline.py](../src/hybrid_baseline.py#L82-L111),
[hybrid_baseline.py](../src/hybrid_baseline.py#L117-L170).
