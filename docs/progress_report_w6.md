# W6 Progress Report — Baseline Implementation

## Completed

- Documented the implemented baseline inputs, representations, parameters,
  scoring, candidate handling, and source locations in
  [BASELINES.md](BASELINES.md).
- Added the reproducible run instructions and output locations to
  [README.md](../README.md#L263).
- Ran a seed-42 sanity check on 21 evaluable users (7 each from Low, Medium,
  and High activity groups). The models were run twice using training data;
  warm validation was used only for the evaluable-user set and hit flags.
- Verified the training shape: 427,957 rows, 54,483 users, and 22,753 items.
- Added consistency tests in
  [test_baseline_consistency.py](../tests/test_baseline_consistency.py).

## Sanity-check evidence

Each cell is PASS count / checked users. The corresponding FAIL count is zero
for every model and check.

| Model | Exactly 10 | No duplicates | No seen items | Warm candidates | Finite scores | Same two runs |
|---|---:|---:|---:|---:|---:|---:|
| Popularity | 21/21 | 21/21 | 21/21 | 21/21 | 21/21 | 21/21 |
| MF | 21/21 | 21/21 | 21/21 | 21/21 | 21/21 | 21/21 |
| Item-kNN | 21/21 | 21/21 | 21/21 | 21/21 | 21/21 | 21/21 |
| TF-IDF CBF | 21/21 | 21/21 | 21/21 | 21/21 | 21/21 | 21/21 |
| Hybrid | 21/21 | 21/21 | 21/21 | 21/21 | 21/21 | 21/21 |

Evidence files:

- `results/w6/sanity_users.csv`
- `results/w6/sanity_checks.csv`
- `results/w6/sample_topn.csv`
- `results/w6/knn_missing_candidates.csv`

The Item-kNN positive matrix contains 22,672 items; the remaining 81 warm
candidates are retained in ranking with score zero. Of those 81, 53 appear as
relevant validation targets for evaluable users.

## Verification

`python -m pytest -q`: **12 passed**. The baseline command sequence in the
README was run with output directed to `results/w6/`. Test data was not read.

## Issues and next week

No sanity-check failures were observed. One methodological detail to review is
the Item-kNN zero-score policy for candidates absent from its positive matrix;
the implementation preserves the common candidate universe, but their final
position is determined by the documented score and `item_id` ordering.

Next week, review this evidence with the group, confirm the Item-kNN
candidate-ordering policy, and use the documented baseline protocol for the
next project milestone. The next milestone's exact requirements are
**tidak dapat diverifikasi** from the files checked for W6.
