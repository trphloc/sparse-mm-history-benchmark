"""Compare re-scored per-trip label scores with the stored ones (exact equality of every value).

    python reproduce/compare_scores.py runs/rescore runs/h1v2-porto
"""

import sys
from pathlib import Path

import pandas as pd

PAIRS = [
    "amend06/score/main-trip-scores.parquet",
    "amend06/score/main-ref-scores.parquet",
    "amend06/score/mask-trip-scores.parquet",
    "amend06/score/mask-ref-scores.parquet",
    "amend07/score/e1-trip-scores.parquet",
    "amend07/score/e1-ref-scores.parquet",
    "amend07a/score/rest-trip-scores.parquet",
]


def main() -> None:
    new_root, old_root = Path(sys.argv[1]), Path(sys.argv[2])
    bad = 0
    for name in PAIRS:
        a, b = pd.read_parquet(new_root / name), pd.read_parquet(old_root / name)
        keys = [c for c in ("method", "level", "trip_id") if c in a.columns]
        a, b = (x.sort_values(keys).reset_index(drop=True) for x in (a, b))
        same = list(a.columns) == list(b.columns) and a.equals(b)
        print(f"{'same' if same else 'DIFFERENT'}  {name}  ({len(a)} rows)")
        bad += not same
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
