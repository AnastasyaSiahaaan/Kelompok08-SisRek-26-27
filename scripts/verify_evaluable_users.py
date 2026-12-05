from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TEST_INTERACTIONS_PATH = (
    ROOT / "data" / "supporting" / "interactions_test_warm.csv"
)
CANDIDATES_PATH = ROOT / "data" / "raw" / "candidate_items_warm.csv"
EVALUABLE_USERS_PATH = (
    ROOT / "data" / "supporting" / "evaluable_users_test_warm.csv"
)


def main():
    split = pd.read_csv(
        TEST_INTERACTIONS_PATH,
        dtype={"user_id": str, "item_id": str},
    )
    candidates = pd.read_csv(CANDIDATES_PATH, dtype={"item_id": str})
    listed_users = pd.read_csv(EVALUABLE_USERS_PATH, dtype={"user_id": str})

    required_columns = {
        "interactions": (split, {"user_id", "item_id", "rating"}),
        "candidates": (candidates, {"item_id"}),
        "evaluable users": (listed_users, {"user_id"}),
    }
    for label, (frame, columns) in required_columns.items():
        missing = columns.difference(frame.columns)
        if missing:
            raise ValueError(
                f"{label} file is missing required columns: {sorted(missing)}"
            )

    if len(split) != 19_760:
        raise ValueError(f"Expected 19,760 warm-test rows; found {len(split)}.")

    warm_test_users = set(split["user_id"])
    candidate_ids = set(candidates["item_id"])
    if len(warm_test_users) != 9_541:
        raise ValueError(
            f"Expected 9,541 warm-test users; found {len(warm_test_users)}."
        )
    if len(candidate_ids) != 22_753:
        raise ValueError(
            f"Expected 22,753 candidate items; found {len(candidate_ids)}."
        )

    ratings = pd.to_numeric(split["rating"], errors="raise")
    relevant = split.loc[
        ratings.ge(4) & split["item_id"].isin(candidate_ids),
        ["user_id"],
    ]
    computed_users = set(relevant["user_id"])
    existing_users = set(listed_users["user_id"])
    if len(existing_users) != len(listed_users):
        raise ValueError("The existing evaluable-user list contains duplicate IDs.")

    matches = computed_users & existing_users
    computed_only = computed_users - existing_users
    listed_only = existing_users - computed_users
    mismatches = computed_only | listed_only

    if computed_users == existing_users:
        relationship = "identical"
        explains_count = "yes: the IDs match exactly"
    elif existing_users <= computed_users:
        relationship = "existing list is a subset of the computed set"
        explains_count = "no: the ID sets differ"
    elif computed_users <= existing_users:
        relationship = "computed set is a subset of the existing list"
        explains_count = "no: the ID sets differ"
    else:
        relationship = "different sets"
        explains_count = "no: the ID sets differ"

    print(f"Test warm interaction rows: {len(split)}")
    print(f"Warm-test users: {len(warm_test_users)}")
    print(f"Candidate items: {len(candidate_ids)}")
    print(f"Users satisfying |R_u| >= 1: {len(computed_users)}")
    print(f"Existing evaluable-list users: {len(existing_users)}")
    print(f"Matching user IDs: {len(matches)}")
    print(f"Non-matching user IDs (symmetric difference): {len(mismatches)}")
    print(f"Computed-only user IDs: {len(computed_only)}")
    print(f"Listed-only user IDs: {len(listed_only)}")
    print(f"Set relationship: {relationship}")
    print(f"Can |R_u| >= 1 explain the 7,950 users? {explains_count}")


if __name__ == "__main__":
    main()
