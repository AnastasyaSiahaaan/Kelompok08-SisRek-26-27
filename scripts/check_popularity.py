import argparse
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

parser = argparse.ArgumentParser()
parser.add_argument(
    "--results-dir",
    type=Path,
    default=BASE_DIR / "results",
)
args = parser.parse_args()

c = pd.read_csv(BASE_DIR / "data" / "raw" / "candidate_items_warm.csv")
r = pd.read_csv(args.results_dir / "popularity_ranking.csv")

print("Jumlah kandidat:", c["item_id"].nunique())
print("Jumlah item ranking:", r["item_id"].nunique())
print("Kandidat yang belum masuk ranking:",
      len(set(c["item_id"]) - set(r["item_id"])))