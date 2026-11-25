"""Compare existing official metrics with train-item-only TF-IDF reruns."""

from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
OFFICIAL_DIR = BASE_DIR / "results"
FIX_DIR = OFFICIAL_DIR / "fix_cp1"
BOOTSTRAP_SAMPLES = 10_000
RANDOM_SEED = 42


def paired_bootstrap_ci(differences):
    rng = np.random.default_rng(RANDOM_SEED)
    samples = np.empty(BOOTSTRAP_SAMPLES, dtype=np.float64)
    n_users = len(differences)
    for index in range(BOOTSTRAP_SAMPLES):
        sample = rng.integers(0, n_users, size=n_users)
        samples[index] = differences[sample].mean()
    return np.quantile(samples, [0.025, 0.975])


def main():
    rows = []
    for model in ("tfidf_cbf", "hybrid"):
        old = pd.read_csv(
            OFFICIAL_DIR / f"{model}_user_metrics.csv",
            dtype={"user_id": str},
        ).set_index("user_id")
        new = pd.read_csv(
            FIX_DIR / f"{model}_user_metrics.csv",
            dtype={"user_id": str},
        ).set_index("user_id")

        if old.index.has_duplicates or new.index.has_duplicates:
            raise AssertionError(f"{model} has duplicate user metric rows.")
        if set(old.index) != set(new.index) or len(new) != 11_659:
            raise AssertionError(
                f"{model} user populations do not match the official 11,659."
            )
        old = old.sort_index()
        new = new.reindex(old.index)

        row = {"model": model}
        for metric, prefix in (
            ("Recall@10", "recall"),
            ("NDCG@10", "ndcg"),
        ):
            differences = (
                new[metric].to_numpy(dtype=np.float64)
                - old[metric].to_numpy(dtype=np.float64)
            )
            ci_low, ci_high = paired_bootstrap_ci(differences)
            delta = float(differences.mean())
            row[f"{metric} lama"] = float(old[metric].mean())
            row[f"{metric} baru"] = float(new[metric].mean())
            row[f"selisih {prefix}"] = delta
            row[f"CI95 {prefix} bawah"] = float(ci_low)
            row[f"CI95 {prefix} atas"] = float(ci_high)
            row[f"CI95 {prefix} exclude zero"] = bool(
                ci_low > 0 or ci_high < 0
            )
        rows.append(row)

    FIX_DIR.mkdir(parents=True, exist_ok=True)
    output = FIX_DIR / "sensitivity_tfidf_fit_scope.csv"
    pd.DataFrame(rows).to_csv(output, index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"Saved paired comparison to {output}")


if __name__ == "__main__":
    main()
