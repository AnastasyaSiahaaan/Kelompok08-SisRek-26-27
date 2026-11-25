import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mf_variants import _stable_top_k  # noqa: E402
from pre_freeze_tuning import _paired_bootstrap_delta, _stable_rank  # noqa: E402


def test_stable_top_k_uses_item_id_for_ties_and_excludes_seen():
    candidate_ids = ["z-item", "b-item", "a-item", "c-item"]
    scores = np.array([1.0, 1.0, 1.0, 0.0])

    ranking = _stable_top_k(scores, candidate_ids, {"b-item"}, k=2)

    assert ranking == ["a-item", "z-item"]


def test_stable_rank_places_seen_items_after_unseen_and_breaks_ties():
    candidate_ids = ["c-item", "b-item", "a-item", "d-item"]
    scores = np.array([0.5, 0.9, 0.9, 0.1])

    ranks = _stable_rank(scores, candidate_ids, {"c-item"})

    assert ranks.tolist() == [4, 2, 1, 3]


def test_paired_bootstrap_compares_same_users():
    old = pd.DataFrame({
        "user_id": ["u1", "u2", "u3"],
        "Recall@10": [0.0, 0.5, 1.0],
        "NDCG@10": [0.0, 0.4, 0.8],
    })
    new = pd.DataFrame({
        "user_id": ["u1", "u2", "u3"],
        "Recall@10": [0.1, 0.6, 1.0],
        "NDCG@10": [0.1, 0.5, 0.8],
    })

    result = _paired_bootstrap_delta(
        old,
        new,
        ["Recall@10", "NDCG@10"],
        samples=100,
        seed=42,
    )

    assert result[0]["new_minus_old"] == 0.06666666666666667
    assert result[1]["new_minus_old"] == 0.06666666666666667
    assert result[0]["ci95_low"] <= result[0]["new_minus_old"]
    assert result[0]["ci95_high"] >= result[0]["new_minus_old"]
