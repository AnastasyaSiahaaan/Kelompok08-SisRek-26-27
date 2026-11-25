import argparse
import sys
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "src"))

import baseline_common
from baseline_common import evaluate_rankings, load_data
from config import POPULARITY_CONFIG


EXPECTED_RECALL = 0.013499
EXPECTED_NDCG = 0.009222
EXPECTED_EVALUABLE_USERS = 11_659


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=BASE_DIR / "results" / "fix_cp1",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train, validation, users, candidates, activity = load_data()
    positive = train[
        train["rating"] >= POPULARITY_CONFIG["positive_threshold"]
    ]
    item_counts = positive.groupby("item_id").size()
    ranking = (
        item_counts.reindex(candidates["item_id"], fill_value=0)
        .rename("positive_interactions")
        .reset_index()
        .sort_values(
            ["positive_interactions", "item_id"],
            ascending=[False, True],
        )
        .reset_index(drop=True)
    )
    ranked_items = ranking["item_id"].astype(str).tolist()
    rankings = {
        str(user_id): ranked_items
        for user_id in users["user_id"].astype(str)
    }

    original_result_dir = baseline_common.RESULT_DIR
    try:
        baseline_common.RESULT_DIR = args.output_dir
        evaluate_rankings(
            "popularity",
            rankings,
            train,
            validation,
            users,
            candidates,
            activity,
        )
    finally:
        baseline_common.RESULT_DIR = original_result_dir

    ranking.to_csv(args.output_dir / "popularity_ranking.csv", index=False)
    overall = pd.read_csv(args.output_dir / "popularity_overall_metrics.csv")
    user_metrics = pd.read_csv(args.output_dir / "popularity_user_metrics.csv")
    actual_recall = float(overall["Recall@10"].iloc[0])
    actual_ndcg = float(overall["NDCG@10"].iloc[0])

    if len(user_metrics) != EXPECTED_EVALUABLE_USERS:
        raise AssertionError(
            f"Expected {EXPECTED_EVALUABLE_USERS} evaluated users, "
            f"got {len(user_metrics)}."
        )
    if (
        round(actual_recall, 6) != EXPECTED_RECALL
        or round(actual_ndcg, 6) != EXPECTED_NDCG
    ):
        raise AssertionError(
            "Popularity metrics changed: "
            f"Recall@10={actual_recall:.9f}, NDCG@10={actual_ndcg:.9f}"
        )

    official = pd.read_csv(
        BASE_DIR / "results" / "popularity_overall_metrics.csv"
    )
    if not (
        abs(actual_recall - float(official["Recall@10"].iloc[0])) <= 1e-12
        and abs(actual_ndcg - float(official["NDCG@10"].iloc[0])) <= 1e-12
    ):
        raise AssertionError(
            "New Popularity metrics differ from the official results."
        )

    print(
        f"Verified {len(user_metrics)} users: "
        f"Recall@10={actual_recall:.9f}, NDCG@10={actual_ndcg:.9f}"
    )
    print(f"New outputs saved under {args.output_dir}")


if __name__ == "__main__":
    main()
