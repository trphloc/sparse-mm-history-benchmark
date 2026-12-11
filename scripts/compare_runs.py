"""Compare two run folders (trips.parquet, gaps.parquet) row by row; exit 1 on any difference.

Used to check that a code change that must not change results (e.g. a faster history query)
reproduces an earlier run exactly: every (method, level, trip) row and every gap row.

    uv run python scripts/compare_runs.py runs/old/tn12 runs/new
    uv run python scripts/compare_runs.py runs/old/tn12 runs/new --level dt=120.0

--level keeps only that level in both runs (e.g. a run with extra levels that repeats one old
level as a replication check).
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

KEYS = ["method", "level", "trip_id"]
IGNORE = {"seconds"}  # wall time differs by design


def compare(a: pd.DataFrame, b: pd.DataFrame, keys: list[str]) -> tuple[int, list[str]]:
    cols = [c for c in a.columns if c in b.columns and c not in IGNORE and c not in keys]
    a = a.sort_values(keys).reset_index(drop=True)
    b = b.sort_values(keys).reset_index(drop=True)
    bad = []
    if len(a) != len(b) or not a[keys].equals(b[keys]):
        return max(len(a), len(b)), ["row keys differ"]
    n = 0
    for c in cols:
        x, y = a[c], b[c]
        diff = ~((x == y) | (x.isna() & y.isna()))
        if diff.any():
            bad.append(f"{c}: {int(diff.sum())} rows")
            n = max(n, int(diff.sum()))
    return n, bad


def only_level(df: pd.DataFrame, level: str) -> pd.DataFrame:
    """Rows of one level (all rows when level is empty)."""
    return df[df["level"] == level] if level else df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("new")
    ap.add_argument("--level", default="", help="compare only this level, e.g. dt=120.0")
    a = ap.parse_args()
    ok = True

    def load(d: str, name: str) -> pd.DataFrame:
        return only_level(pd.read_parquet(Path(d) / name), a.level)

    ta, tb = load(a.ref, "trips.parquet"), load(a.new, "trips.parquet")
    if a.level and tb.empty:
        print(f"no rows at level {a.level}")
        sys.exit(1)
    n, bad = compare(ta, tb, KEYS)
    print(f"trips: {len(tb)} rows, methods {sorted(tb.method.unique())}; differing: {n} {bad}")
    ok &= n == 0
    ga, gb = load(a.ref, "gaps.parquet"), load(a.new, "gaps.parquet")
    gkeys = [k for k in ("method", "level", "trip_id", "k") if k in ga.columns]
    n, bad = compare(ga, gb, gkeys)
    print(f"gaps: {len(gb)} rows; differing: {n} {bad}")
    ok &= n == 0
    print("EXACT MATCH" if ok else "MISMATCH")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
