"""Consistency checks for the W6 baseline sanity-check evidence."""

import ast
import hashlib
import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from baseline_common import load_data  # noqa: E402
from sanity_check_baselines import choose_sanity_users  # noqa: E402

EVIDENCE_DIR = ROOT / "results" / "w6"
MODEL_NAMES = {"popularity", "mf", "tfidf_cbf", "hybrid", "item_knn"}
MODEL_FILES = (
    "popularity_baseline.py",
    "mf_baseline.py",
    "item_knn_baseline.py",
    "tfidf_cbf_baseline.py",
    "hybrid_baseline.py",
)


class TestBaselineConsistency(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        required = (
            EVIDENCE_DIR / "sanity_users.csv",
            EVIDENCE_DIR / "sanity_checks.csv",
            EVIDENCE_DIR / "sample_topn.csv",
        )
        missing = [path for path in required if not path.exists()]
        if missing:
            raise AssertionError(
                "Run scripts/sanity_check_baselines.py before pytest; missing "
                + ", ".join(str(path.relative_to(ROOT)) for path in missing)
            )
        cls.sanity_users = pd.read_csv(required[0], dtype={"user_id": str})
        cls.checks = pd.read_csv(required[1], dtype={"user_id": str})
        cls.topn = pd.read_csv(required[2], dtype={"user_id": str, "item_id": str})
        cls.train, _, cls.users, cls.candidates, cls.activity = load_data()

    def test_seed_42_selects_seven_users_per_activity_group(self):
        expected = choose_sanity_users(self.users, self.activity)
        pd.testing.assert_frame_equal(
            self.sanity_users.reset_index(drop=True),
            expected.reset_index(drop=True),
        )
        self.assertEqual(len(self.sanity_users), 21)
        self.assertEqual(
            self.sanity_users["group"].value_counts().to_dict(),
            {"Low": 7, "Medium": 7, "High": 7},
        )

    def test_each_model_ranking_is_identical_on_two_runs(self):
        self.assertEqual(set(self.checks["model"]), MODEL_NAMES)
        self.assertEqual(len(self.checks), 21 * len(MODEL_NAMES))
        self.assertTrue(
            (self.checks["check_deterministic"] == "PASS").all()
        )
        self.assertTrue(
            (self.checks["run1_signature"] == self.checks["run2_signature"]).all()
        )
        for row in self.checks.itertuples(index=False):
            ranking = self.topn[
                (self.topn["model"] == row.model)
                & (self.topn["user_id"] == row.user_id)
            ].sort_values("rank")["item_id"].tolist()
            signature = hashlib.sha256(
                "\n".join(ranking).encode("utf-8")
            ).hexdigest()
            self.assertEqual(signature, row.run1_signature)

    def test_all_rankings_use_warm_candidates_and_exclude_seen_items(self):
        self.assertEqual(len(self.candidates), 22_753)
        candidate_ids = set(self.candidates["item_id"].astype(str))
        train_seen = (
            self.train.assign(
                user_id=self.train["user_id"].astype(str),
                item_id=self.train["item_id"].astype(str),
            )
            .groupby("user_id")["item_id"]
            .apply(set)
            .to_dict()
        )
        self.assertEqual(set(self.topn["model"]), MODEL_NAMES)
        self.assertEqual(len(self.topn), 21 * len(MODEL_NAMES) * 10)
        self.assertTrue(
            self.topn.groupby(["model", "user_id"]).size().eq(10).all()
        )
        self.assertTrue(set(self.topn["item_id"]).issubset(candidate_ids))
        self.assertTrue(
            all(
                item_id not in train_seen.get(user_id, set())
                for user_id, item_id in self.topn[["user_id", "item_id"]].itertuples(
                    index=False, name=None
                )
            )
        )
        self.assertTrue(
            (self.checks["check_all_warm_candidates"] == "PASS").all()
        )
        self.assertTrue((self.checks["check_no_seen_items"] == "PASS").all())

    def test_training_loader_guards_expected_shape_and_fit_sources(self):
        self.assertEqual(
            (
                len(self.train),
                self.train["user_id"].nunique(),
                self.train["item_id"].nunique(),
            ),
            (427_957, 54_483, 22_753),
        )

        common_path = ROOT / "src" / "baseline_common.py"
        common_source = common_path.read_text(encoding="utf-8")
        common_tree = ast.parse(common_source)
        load_data_node = next(
            node
            for node in common_tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "load_data"
        )
        load_data_source = ast.get_source_segment(common_source, load_data_node)
        self.assertIn("interactions_train.csv", load_data_source)
        self.assertIn("assert_training_integrity(train)", load_data_source)
        self.assertIn("interactions_validation_warm.csv", load_data_source)
        self.assertNotIn("interactions_validation.csv", load_data_source)
        self.assertNotIn("interactions_test", load_data_source)

        for filename in MODEL_FILES:
            source = (ROOT / "src" / filename).read_text(encoding="utf-8")
            self.assertIn("load_data", source, filename)
            self.assertNotIn("interactions_validation.csv", source, filename)
            self.assertNotIn("interactions_test", source, filename)
            tree = ast.parse(source)
            parents = {
                child: parent
                for parent in ast.walk(tree)
                for child in ast.iter_child_nodes(parent)
            }

            def enclosing_function(node):
                current = parents.get(node)
                while current is not None:
                    if isinstance(current, ast.FunctionDef):
                        return current.name
                    current = parents.get(current)
                return None

            for node in ast.walk(tree):
                if not (
                    isinstance(node, ast.Name)
                    and node.id == "validation"
                    and isinstance(node.ctx, ast.Load)
                ):
                    continue
                if enclosing_function(node) == "save_missing_candidate_report":
                    continue
                parent = parents.get(node)
                if isinstance(parent, ast.keyword):
                    self.assertEqual(parent.arg, "validation", filename)
                    parent = parents.get(parent)
                self.assertIsInstance(parent, ast.Call, filename)
                call_name = (
                    parent.func.id
                    if isinstance(parent.func, ast.Name)
                    else None
                )
                self.assertIn(
                    call_name,
                    {"evaluate_rankings", "save_missing_candidate_report"},
                    f"{filename} uses validation outside evaluation/reporting",
                )


if __name__ == "__main__":
    unittest.main()
