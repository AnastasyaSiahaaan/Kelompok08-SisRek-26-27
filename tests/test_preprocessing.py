from pathlib import Path
import sys
import unittest

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "src"))

from baseline_common import load_items_train_only


class TestTrainOnlyMetadata(unittest.TestCase):
    def test_metadata_fit_scope_matches_warm_train_items(self):
        train = pd.read_csv(
            BASE_DIR / "data" / "raw" / "interactions_train.csv",
            dtype={"user_id": str, "item_id": str},
        )
        train_items = set(train["item_id"])
        items = load_items_train_only(train)
        cold_validation_items = set(
            pd.read_csv(
                BASE_DIR
                / "data"
                / "supporting"
                / "interactions_validation_cold_item.csv",
                usecols=["item_id"],
                dtype={"item_id": str},
            )["item_id"]
        )

        self.assertEqual(len(items), 22_753)
        self.assertEqual(set(items["item_id"]), train_items)
        self.assertTrue(set(items["item_id"]).isdisjoint(cold_validation_items))


if __name__ == "__main__":
    unittest.main()
