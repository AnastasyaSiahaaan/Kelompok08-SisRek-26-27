"""Generate training-only EDA outputs for the Track A project."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from baseline_common import assert_training_integrity
from config import TRACK_A_ACTIVITY_BINS, TRACK_A_ACTIVITY_LABELS


BASE_DIR = Path(__file__).resolve().parent.parent
TRAIN_PATH = BASE_DIR / "data" / "raw" / "interactions_train.csv"
EVALUABLE_USERS_PATH = (
    BASE_DIR
    / "data"
    / "supporting"
    / "evaluable_users_validation_warm.csv"
)
OUTPUT_DIR = BASE_DIR / "results" / "eda_train"


def gini(values):
    values = np.asarray(values, dtype=np.float64)
    if np.any(values < 0):
        raise ValueError("Gini values must be non-negative.")
    total = values.sum()
    if len(values) == 0 or total == 0:
        return 0.0
    ordered = np.sort(values)
    ranks = np.arange(1, len(ordered) + 1, dtype=np.float64)
    return float(
        (2 * np.dot(ranks, ordered) / (len(ordered) * total))
        - (len(ordered) + 1) / len(ordered)
    )


def activity_group_sizes(activity, evaluable_user_ids):
    activity = activity.copy()
    activity["group"] = pd.cut(
        activity["train_interactions"],
        bins=TRACK_A_ACTIVITY_BINS,
        labels=TRACK_A_ACTIVITY_LABELS,
        include_lowest=True,
    )
    evaluable = activity[activity["user_id"].isin(evaluable_user_ids)]

    rows = []
    for population, frame in (
        ("all_training_users", activity),
        ("evaluable_users", evaluable),
    ):
        counts = (
            frame["group"]
            .value_counts(sort=False)
            .reindex(TRACK_A_ACTIVITY_LABELS, fill_value=0)
        )
        denominator = len(frame)
        for group, count in counts.items():
            rows.append(
                {
                    "population": population,
                    "activity_group": group,
                    "users": int(count),
                    "share": count / denominator if denominator else 0.0,
                }
            )
    return pd.DataFrame(rows)


def main(output_dir=OUTPUT_DIR):
    output_dir = Path(output_dir)
    if not output_dir.is_absolute():
        output_dir = BASE_DIR / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(
        TRAIN_PATH,
        dtype={"user_id": str, "item_id": str},
    )
    assert_training_integrity(train)

    user_counts = (
        train.groupby("user_id")
        .size()
        .rename("train_interactions")
        .reset_index()
    )
    item_counts = (
        train.groupby("item_id")
        .size()
        .rename("train_interactions")
        .reset_index()
    )

    # This file supplies only evaluation user IDs, not validation rows or labels.
    evaluable_users = pd.read_csv(
        EVALUABLE_USERS_PATH,
        usecols=["user_id"],
        dtype={"user_id": str},
    )
    if evaluable_users["user_id"].nunique() != 11_659:
        raise AssertionError("Expected 11,659 unique evaluable users.")

    interactions = len(train)
    n_users = train["user_id"].nunique()
    n_items = train["item_id"].nunique()
    density = interactions / (n_users * n_items)
    positive_count = int((train["rating"] >= 4).sum())
    timestamps = pd.to_datetime(train["timestamp"], unit="ms", utc=True)

    summary = pd.DataFrame(
        [
            {
                "users": n_users,
                "items": n_items,
                "interactions": interactions,
                "density": density,
                "sparsity": 1.0 - density,
                "mean_rating": train["rating"].mean(),
                "positive_rating_count": positive_count,
                "positive_rating_share": positive_count / interactions,
                "timestamp_min_utc": timestamps.min().isoformat(),
                "timestamp_max_utc": timestamps.max().isoformat(),
            }
        ]
    )
    summary.to_csv(output_dir / "summary.csv", index=False)

    (
        train.groupby("rating")
        .size()
        .rename("interactions")
        .reset_index()
        .sort_values("rating")
        .to_csv(output_dir / "rating_distribution.csv", index=False)
    )

    for name, counts in (
        ("user_interaction_distribution.csv", user_counts),
        ("item_interaction_distribution.csv", item_counts),
    ):
        (
            counts.groupby("train_interactions")
            .size()
            .rename("entity_count")
            .reset_index()
            .sort_values("train_interactions")
            .to_csv(output_dir / name, index=False)
        )

    sorted_item_counts = item_counts["train_interactions"].sort_values(
        ascending=False
    )
    concentration_rows = []
    for top_share in (0.01, 0.10, 0.20):
        n_top = int(np.ceil(len(sorted_item_counts) * top_share))
        top_interactions = int(sorted_item_counts.iloc[:n_top].sum())
        concentration_rows.append(
            {
                "top_item_share": top_share,
                "items_in_top": n_top,
                "interactions_in_top": top_interactions,
                "interaction_share": top_interactions / interactions,
            }
        )
    pd.DataFrame(concentration_rows).to_csv(
        output_dir / "popularity_concentration.csv", index=False
    )

    pd.DataFrame(
        [
            {"entity": "user", "gini": gini(user_counts["train_interactions"])},
            {"entity": "item", "gini": gini(item_counts["train_interactions"])},
        ]
    ).to_csv(output_dir / "gini_coefficients.csv", index=False)

    group_sizes = activity_group_sizes(
        user_counts,
        set(evaluable_users["user_id"]),
    )
    if group_sizes.loc[
        group_sizes["population"] == "all_training_users", "users"
    ].sum() != 54_483:
        raise AssertionError("Activity groups do not cover all training users.")
    if group_sizes.loc[
        group_sizes["population"] == "evaluable_users", "users"
    ].sum() != 11_659:
        raise AssertionError("Activity groups do not cover all evaluable users.")
    group_sizes.to_csv(output_dir / "activity_group_sizes.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4))
    ratings = sorted(train["rating"].dropna().unique())
    ax.hist(
        train["rating"],
        bins=np.arange(min(ratings) - 0.5, max(ratings) + 1.5, 1),
        edgecolor="black",
    )
    ax.set(
        title="Training rating distribution",
        xlabel="Rating",
        ylabel="Interactions",
    )
    ax.set_xticks(ratings)
    fig.tight_layout()
    fig.savefig(output_dir / "rating_histogram.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    user_values = user_counts["train_interactions"]
    bins = np.logspace(0, np.log10(user_values.max()), 30)
    ax.hist(user_values, bins=bins, log=True, edgecolor="black")
    ax.set_xscale("log")
    ax.set(
        title="Training interactions per user",
        xlabel="Interactions per user (log scale)",
        ylabel="Users (log scale)",
    )
    fig.tight_layout()
    fig.savefig(output_dir / "user_interaction_distribution.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ranks = np.arange(1, len(sorted_item_counts) + 1)
    ax.plot(ranks, sorted_item_counts.to_numpy())
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set(
        title="Training item popularity",
        xlabel="Item rank (log scale)",
        ylabel="Interactions (log scale)",
    )
    fig.tight_layout()
    fig.savefig(output_dir / "item_popularity_rank.png", dpi=200)
    plt.close(fig)

    print(summary.to_string(index=False))
    print(f"EDA outputs written to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Output directory (default: results/eda_train).",
    )
    main(parser.parse_args().output_dir)
