import hashlib
import importlib.util
import subprocess
from pathlib import Path

import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "scripts" / "run_final_eval.py"
SPEC = importlib.util.spec_from_file_location("run_final_eval", SCRIPT_PATH)
run_final_eval = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(run_final_eval)


def _git(repo, *args):
    subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )


def _new_repo(tmp_path, with_tag=True):
    repo = tmp_path / "fake_repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Freeze Test")
    _git(repo, "config", "user.email", "freeze-test@example.invalid")
    (repo / "src").mkdir()
    (repo / "scripts").mkdir()
    (repo / "src" / "frozen.py").write_text("value = 1\n", encoding="utf-8")
    (repo / "scripts" / "base.py").write_text("value = 1\n", encoding="utf-8")
    _git(repo, "add", "src", "scripts")
    _git(repo, "commit", "-m", "initial")
    if with_tag:
        _git(repo, "tag", "freeze-v1")
    return repo


def test_rejects_missing_freeze_tag(tmp_path):
    repo = _new_repo(tmp_path, with_tag=False)

    with pytest.raises(run_final_eval.FinalEvalGuardError, match="does not exist"):
        run_final_eval.guard_freeze_tag(repo)


def test_rejects_modified_file_under_frozen_pipeline(tmp_path):
    repo = _new_repo(tmp_path)
    (repo / "src" / "frozen.py").write_text("value = 2\n", encoding="utf-8")
    _git(repo, "add", "src/frozen.py")
    _git(repo, "commit", "-m", "change frozen file")

    with pytest.raises(run_final_eval.FinalEvalGuardError, match="Only newly added"):
        run_final_eval.guard_only_new_pipeline_files(repo)


def test_rejects_dirty_worktree(tmp_path):
    repo = _new_repo(tmp_path)
    (repo / "untracked.txt").write_text("dirty\n", encoding="utf-8")

    with pytest.raises(run_final_eval.FinalEvalGuardError, match="clean working tree"):
        run_final_eval.guard_clean_worktree(repo)


def test_accepts_new_pipeline_file_but_not_modified_frozen_file(tmp_path):
    repo = _new_repo(tmp_path)
    (repo / "scripts" / "run_final_eval.py").write_text(
        "new_file = True\n",
        encoding="utf-8",
    )
    _git(repo, "add", "scripts/run_final_eval.py")
    _git(repo, "commit", "-m", "add final evaluator")

    run_final_eval.guard_only_new_pipeline_files(repo)


def test_rejects_mismatched_frozen_checksum(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    input_path = repo / "frozen.csv"
    content = b"frozen,data\r\n1,2\r\n"
    input_path.write_bytes(content)
    forms = run_final_eval._newline_hashes(content)
    raw_hash = hashlib.sha256(content).hexdigest()
    manifest = repo / "FREEZE_CONFIG.md"
    manifest.write_text(
        f"| `frozen.csv` | `{raw_hash}` |\n",
        encoding="utf-8",
    )
    expected = {
        "frozen.csv": {
            "documented_sha256": raw_hash,
            **forms,
        }
    }

    run_final_eval.guard_frozen_hashes(repo, manifest, expected)
    input_path.write_bytes(b"changed,data\r\n1,2\r\n")
    with pytest.raises(run_final_eval.FinalEvalGuardError, match="checksum mismatch"):
        run_final_eval.guard_frozen_hashes(repo, manifest, expected)


def test_test_split_requires_confirmation_but_validation_does_not():
    with pytest.raises(run_final_eval.FinalEvalGuardError, match="--confirm-final-test"):
        run_final_eval.require_confirmation("test", False)

    run_final_eval.require_confirmation("validation", False)


def test_test_split_rejects_unfilled_paths():
    with pytest.raises(
        run_final_eval.FinalEvalGuardError,
        match="Path file test belum diisi; isi di W13 setelah paket FinalTest dibuka.",
    ):
        run_final_eval.require_test_paths({
            "interactions": None,
            "evaluable_users": None,
            "candidates": None,
        })


def test_rejects_existing_final_test_lock(tmp_path):
    repo = tmp_path / "repo"
    lock = repo / "results" / "final" / ".lock"
    lock.parent.mkdir(parents=True)
    lock.write_text("already started\n", encoding="utf-8")

    with pytest.raises(run_final_eval.FinalEvalGuardError, match="lock already exists"):
        run_final_eval.acquire_final_test_lock(repo)


def test_users_without_relevant_targets_receive_zero_metrics():
    data = (
        pd.DataFrame({
            "user_id": ["u1"],
            "item_id": ["seen"],
            "rating": [5],
        }),
        pd.DataFrame(columns=["user_id", "item_id", "rating"]),
        pd.DataFrame({"user_id": ["u1"]}),
        pd.DataFrame({"item_id": ["candidate"]}),
        pd.DataFrame(),
    )
    helpers = {
        "EVAL_CONFIG": {"relevant_threshold": 4, "top_k": 10},
        "calculate_recall_ndcg_at_k": lambda *args, **kwargs: pytest.fail(
            "Metric helper must not run when there are no relevant targets."
        ),
    }

    metrics, _, _ = run_final_eval._evaluate_model(
        {"u1": ["candidate"]},
        data,
        helpers,
        {"u1": "Low"},
    )

    assert metrics.loc[0, "Recall@10"] == 0.0
    assert metrics.loc[0, "NDCG@10"] == 0.0
    assert metrics.loc[0, "HitRate@10"] == 0.0
