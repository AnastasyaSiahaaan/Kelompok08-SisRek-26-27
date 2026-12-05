import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import run_final_eval


def main():
    config = run_final_eval._load_config(ROOT)
    output_dir = ROOT / "results" / "final"
    helpers = run_final_eval._load_frozen_helpers(ROOT, output_dir)
    train, _, users, _, activity = run_final_eval._read_split_data(
        ROOT,
        config,
        "test",
        helpers,
    )
    group_map = run_final_eval._activity_group_map(activity, helpers)

    evaluable_user_ids = set(users["user_id"].astype(str))
    missing_groups = evaluable_user_ids.difference(group_map)
    if missing_groups:
        raise ValueError(
            f"{len(missing_groups)} evaluable users have no activity-group assignment."
        )

    unknown_groups = {
        group_map[user_id]
        for user_id in evaluable_user_ids
        if group_map[user_id] not in {"Low", "Medium", "High"}
    }
    if unknown_groups:
        raise ValueError(
            f"Unexpected activity groups among evaluable users: "
            f"{sorted(unknown_groups)}"
        )

    positive_training_users = set(
        train.loc[
            pd.to_numeric(train["rating"], errors="raise").ge(4),
            "user_id",
        ].astype(str)
    )
    zero_positive_users = evaluable_user_ids - positive_training_users

    rows = []
    for group in ("Overall", "Low", "Medium", "High"):
        group_users = (
            evaluable_user_ids
            if group == "Overall"
            else {
                user_id
                for user_id in evaluable_user_ids
                if group_map[user_id] == group
            }
        )
        zero_count = len(group_users & zero_positive_users)
        total_count = len(group_users)
        percentage = (
            100.0 * zero_count / total_count
            if total_count
            else 0.0
        )
        rows.append(
            {
                "activity_group": group,
                "total_evaluable_users": total_count,
                "zero_positive_users": zero_count,
                "percentage": percentage,
            }
        )

    result = pd.DataFrame(
        rows,
        columns=[
            "activity_group",
            "total_evaluable_users",
            "zero_positive_users",
            "percentage",
        ],
    )
    output_path = output_dir / "fallback_counts.csv"
    result.to_csv(output_path, index=False)
    print(result.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()
