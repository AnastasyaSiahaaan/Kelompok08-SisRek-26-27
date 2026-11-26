import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from baseline_common import (
    assert_no_seen_items,
    assert_same_candidates,
    assert_temporal_split,
    assert_top10_unique,
)


def _warm_candidates():
    return [f"item-{index}" for index in range(22_753)]


def test_temporal_split_accepts_ordered_timestamps_and_prints_utc(capsys):
    train = pd.DataFrame({"timestamp": [1_000, 2_000]})
    validation = pd.DataFrame({"timestamp": [2_001, 3_000]})

    assert_temporal_split(train, validation)

    output = capsys.readouterr().out
    assert "Training max timestamp (UTC):" in output
    assert "Validation min timestamp (UTC):" in output
    assert "+00:00" in output


def test_temporal_split_rejects_overlapping_timestamps():
    train = pd.DataFrame({"timestamp": [1_000, 2_001]})
    validation = pd.DataFrame({"timestamp": [2_000, 3_000]})

    with pytest.raises(AssertionError, match="Temporal split violation"):
        assert_temporal_split(train, validation)


def test_same_candidates_accepts_exact_warm_universe():
    candidates = _warm_candidates()

    assert_same_candidates(candidates, candidates)


def test_same_candidates_rejects_missing_or_duplicate_ids():
    expected = _warm_candidates()
    missing = expected[:-1]
    duplicate = expected[:-1] + [expected[0], expected[-1]]

    with pytest.raises(AssertionError, match="exact warm candidate universe"):
        assert_same_candidates(missing, expected)
    with pytest.raises(AssertionError, match="duplicate item IDs"):
        assert_same_candidates(duplicate, expected)


def test_no_seen_items_accepts_unseen_and_rejects_seen():
    train = pd.DataFrame({
        "user_id": ["u1", "u2"],
        "item_id": ["seen-1", "seen-2"],
    })

    assert_no_seen_items({"u1": ["new-1"], "u2": ["new-2"]}, train)
    with pytest.raises(AssertionError, match="training-seen items"):
        assert_no_seen_items({"u1": ["seen-1"]}, train)


def test_top10_unique_accepts_unique_and_rejects_duplicates():
    assert_top10_unique({"u1": [f"item-{index}" for index in range(10)]})

    with pytest.raises(AssertionError, match="duplicate item IDs"):
        assert_top10_unique({"u1": ["item-1", "item-1"]})
