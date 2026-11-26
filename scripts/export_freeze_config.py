"""Generate the experiment freeze record from selected CP2 artifacts."""

import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config import (  # noqa: E402
    EVAL_CONFIG,
    ITEM_KNN_CONFIG,
    RANDOM_SEED,
    TRACK_A_ACTIVITY_BINS,
    TRACK_A_ACTIVITY_LABELS,
)


RESULT_DIR = Path(
    os.environ.get("RECOMMENDER_RESULTS_DIR", ROOT / "results" / "cp2")
)
INPUT_FILES = [
    ROOT / "data" / "raw" / "interactions_train.csv",
    ROOT / "data" / "supporting" / "interactions_validation_warm.csv",
    ROOT / "data" / "raw" / "candidate_items_warm.csv",
    ROOT / "data" / "supporting" / "evaluable_users_validation_warm.csv",
    ROOT / "data" / "raw" / "items.csv",
]
PACKAGE_NAMES = ["pandas", "numpy", "scipy", "scikit-learn"]


def _git(*args):
    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
        text=True,
        stderr=subprocess.STDOUT,
    ).strip()


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _versions():
    versions = {"Python": sys.version.split()[0]}
    for package in PACKAGE_NAMES:
        versions[package] = importlib.metadata.version(package)
    return versions


def _fence(value):
    return "```json\n" + json.dumps(value, indent=2, sort_keys=True) + "\n```"


def main():
    dirty_code = _git("status", "--porcelain", "--", "src/", "scripts/")
    if dirty_code:
        raise RuntimeError(
            "Cannot export freeze config while src/ or scripts/ has uncommitted "
            "changes:\n" + dirty_code
        )

    selection_path = RESULT_DIR / "selected_configurations.json"
    if not selection_path.is_file():
        raise FileNotFoundError(
            f"Missing generated selection file: {selection_path}"
        )
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    required = {
        "best_mf",
        "best_cbf",
        "best_hybrid",
        "mf_parameters",
        "tfidf_parameters",
        "hybrid_parameters",
        "item_knn_parameters",
    }
    missing = required - set(selection)
    if missing:
        raise ValueError(
            "Selected configuration lacks required fields: "
            + ", ".join(sorted(missing))
        )

    if not all(path.is_file() for path in INPUT_FILES):
        absent = [str(path) for path in INPUT_FILES if not path.is_file()]
        raise FileNotFoundError("Required freeze input files are missing: " + ", ".join(absent))

    git_hash = _git("rev-parse", "HEAD")
    working_tree = "clean" if not _git("status", "--porcelain") else "dirty"
    versions = _versions()
    bin_edges = TRACK_A_ACTIVITY_BINS
    activity_definitions = (
        f"{TRACK_A_ACTIVITY_LABELS[0]}: <= {bin_edges[1]}; "
        f"{TRACK_A_ACTIVITY_LABELS[1]}: {int(bin_edges[1]) + 1}-"
        f"{int(bin_edges[2])}; "
        f"{TRACK_A_ACTIVITY_LABELS[2]}: >= {int(bin_edges[2]) + 1}"
    )
    checksums = {
        path.relative_to(ROOT).as_posix(): _sha256(path)
        for path in INPUT_FILES
    }
    lines = [
        "# Freeze Configuration",
        "",
        "Generated from `results/cp2/selected_configurations.json` by "
        "`scripts/export_freeze_config.py`.",
        "",
        "## Selected models and parameters",
        "",
        f"- **MF:** `{selection['best_mf']}`",
        _fence(selection["mf_parameters"]),
        f"- **TF-IDF CBF:** `{selection['best_cbf']}`",
        _fence(selection["tfidf_parameters"]),
        f"- **Hybrid:** `{selection['best_hybrid']}`",
        _fence(selection["hybrid_parameters"]),
        f"- **Item-kNN shrinkage:** `{selection['item_knn_parameters'].get('shrinkage', ITEM_KNN_CONFIG['shrinkage'])}`",
        "",
        "## Runtime and protocol",
        "",
        f"- **Seed:** {RANDOM_SEED}",
        f"- **Runtime/packages:** `{json.dumps(versions, sort_keys=True)}`",
        f"- **Activity groups:** {activity_definitions}",
        f"- **Relevance:** validation rating >= {EVAL_CONFIG['relevant_threshold']}",
        f"- **Cutoff:** K={EVAL_CONFIG['top_k']}",
        "- **Candidate universe:** 22,753 warm items; training-seen items are excluded.",
        "- **Evaluable users:** 11,659 warm-validation users.",
        "",
        "## Input SHA-256",
        "",
        "| File | SHA-256 |",
        "|---|---|",
    ]
    lines.extend(
        f"| `{filename}` | `{checksum}` |"
        for filename, checksum in checksums.items()
    )
    lines.extend([
        "",
        "## Git provenance",
        "",
        f"- **Commit:** `{git_hash}`",
        f"- **Working tree:** **{working_tree}**",
        "",
    ])
    target = ROOT / "docs" / "FREEZE_CONFIG.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines), encoding="utf-8")
    print(f"Generated {target.relative_to(ROOT)}")
    print(f"Git commit: {git_hash}; working tree: {working_tree}")


if __name__ == "__main__":
    main()
