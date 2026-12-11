"""Cost sample: a seeded random order of scorable all-eligible test trips.

Frame: the top-15,000 all-eligible manifest of a city, kept when its test pseudo-GT is a single
connected segment (the trips that every method was scored on). The output lists every frame trip
in a random order (seed 20261124); a sample of n trips is the first n rows, so smaller samples are
nested in larger ones. Timing only: no method is run and no score is read.

    uv run python scripts/h1v2_cost_sample.py --city porto
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", required=True, choices=["porto"])
    ap.add_argument("--top", type=int, default=15000)
    ap.add_argument("--seed", type=int, default=20261124)
    a = ap.parse_args()
    man = pd.read_csv(f"data/h1v2/{a.city}-test-manifest-all.csv", dtype={"trip_id": str})
    frame = man[man["rank"] < a.top].trip_id
    pgt = pd.read_parquet(
        f"data/pgt/{a.city}-x800-test-h1v2-union15k.parquet", columns=["trip_id", "n_segments"]
    )
    ok = set(pgt[pgt.n_segments == 1].trip_id.astype(str))
    frame = sorted(t for t in frame if t in ok)
    order = np.random.default_rng(a.seed).permutation(len(frame))
    out = Path(f"data/h1v2/{a.city}-cost-sample.csv")
    pd.DataFrame({"trip_id": [frame[i] for i in order], "order": range(len(frame))}).to_csv(
        out, index=False
    )
    print(f"{out}: {len(frame)} trips, sha256 {hashlib.sha256(out.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
