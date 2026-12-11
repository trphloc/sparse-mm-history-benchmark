"""Ranked manifest of the trips of one month, before any matching.

Valid trips follow the H1 input rule of ``build_pseudo_gt.py`` (start inside [start, end),
``n >= 5``). Trips listed in ``--exclude`` (CSV with ``trip_id``; for the test month: the
trips whose H1 results were already seen) are removed. Every remaining trip gets a random rank
(``--seed``), so "the first N trips" is fixed before any result exists. The manifest also
stores input-only fields used by the secondary analyses:

* ``vehicle_day``: taxi id and local calendar day of the trip start (bootstrap clusters);
* ``kept_dt{v}``: points left by ``sparsify_interval`` at each level (always >= 2);
* ``max_gap_s`` / ``flag_gap300``: largest time gap between consecutive GPS points;
* ``max_speed_kmh`` / ``flag_jump200``: largest implied speed between consecutive points.

With ``--min-kept K`` only trips keeping at least K points at every level enter the manifest
(K = 5 in the paper: a trip with only its two end points is not a map-matching problem).

Reads only the trips file (no pseudo-GT, no results). Writes ``<out>.csv`` and ``<out>.json``
(arguments, input and exclusion hashes, counts, manifest hash).

    uv run python scripts/h1v2_manifest.py --trips data/porto/trips.parquet \
        --start 2014-06-01 --end 2014-07-01 --exclude data/porto/excluded-seen.csv \
        --out data/h1v2/porto-test-2014-06-manifest
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from hmm_hist.data import Trip, sparsify_interval, uniform_times

LEVELS = (30, 60, 120, 180, 240, 300)
GAP_FLAG_S = 300.0
JUMP_FLAG_KMH = 200.0


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def select(df: pd.DataFrame, start: str, end: str, min_points: int, exclude: set) -> pd.DataFrame:
    """Valid trips of [start, end) minus the excluded ids (the H1 input rule)."""
    st = pd.to_datetime(df.start, errors="coerce")
    keep = (st >= start) & (st < end) & (df.n >= min_points) & ~df.trip_id.isin(exclude)
    return df[keep]


def rank(ids: pd.Series, seed: int) -> pd.Series:
    """Random rank 0..n-1, independent of the row order of the input file."""
    order = np.random.default_rng(seed).permutation(len(ids))
    sorted_ids = np.sort(ids.to_numpy())
    return pd.Series(order, index=sorted_ids).reindex(ids.to_numpy()).to_numpy()


def trip_features(x, y, t) -> dict:
    xy = np.column_stack([np.asarray(x, float), np.asarray(y, float)])
    t = np.asarray(t, float)
    trip = Trip(0, xy, t=t)
    out = {f"kept_dt{v}": len(sparsify_interval(trip, float(v))) for v in LEVELS}
    dt = np.diff(t)
    step = np.hypot(*np.diff(xy, axis=0).T)
    with np.errstate(divide="ignore", invalid="ignore"):
        kmh = np.where(dt > 0, step / dt * 3.6, np.inf if len(dt) else 0.0)
    out["max_gap_s"] = float(dt.max()) if len(dt) else 0.0
    out["max_speed_kmh"] = float(kmh.max()) if len(kmh) else 0.0
    out["flag_gap300"] = out["max_gap_s"] > GAP_FLAG_S
    out["flag_jump200"] = out["max_speed_kmh"] > JUMP_FLAG_KMH
    return out


def eligible(man: pd.DataFrame, min_kept: int) -> pd.DataFrame:
    """Trips with at least ``min_kept`` points at every level; ranks renumbered 0..n-1 in order."""
    ok = np.all([man[f"kept_dt{v}"] >= min_kept for v in LEVELS], axis=0)
    out = man[ok].sort_values("rank").reset_index(drop=True)
    out["rank_all"] = out["rank"]
    out["rank"] = np.arange(len(out))
    return out


def build(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    dur = (
        pd.to_datetime(df.end, errors="coerce") - pd.to_datetime(df.start, errors="coerce")
    ).dt.total_seconds()
    exact = "t" in df.columns
    rows = []
    for r, d in zip(df.itertuples(index=False), dur, strict=True):
        t = r.t if exact else uniform_times(len(r.x), d)
        rows.append(trip_features(r.x, r.y, t))
    feat = pd.DataFrame(rows, index=df.index)
    day = pd.to_datetime(df.start, errors="coerce").dt.strftime("%Y-%m-%d")
    out = pd.DataFrame(
        {
            "trip_id": df.trip_id.to_numpy(),
            "rank": rank(df.trip_id, seed),
            "vehicle_day": df.taxi_id.astype(str).to_numpy() + "_" + day.to_numpy(),
            "n": df.n.to_numpy(),
        }
    )
    out = pd.concat([out, feat.reset_index(drop=True)], axis=1)
    return out.sort_values("rank").reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trips", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--exclude", default="", help="CSV with trip_id to remove (seen H1 trips)")
    ap.add_argument("--min-points", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261121)
    ap.add_argument("--min-kept", type=int, default=0, help="min points kept at every level")
    ap.add_argument("--out", required=True, help="output path without extension")
    a = ap.parse_args()

    df = pd.read_parquet(a.trips)
    exclude = set(pd.read_csv(a.exclude).trip_id) if a.exclude else set()
    sel = select(df, a.start, a.end, a.min_points, exclude)
    man = build(sel, a.seed)
    n_before = len(man)
    if a.min_kept:
        man = eligible(man, a.min_kept)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    man.to_csv(a.out + ".csv", index=False)
    meta = dict(
        args=vars(a),
        trips_sha256=sha256(a.trips),
        exclude_sha256=sha256(a.exclude) if a.exclude else None,
        n_excluded_requested=len(exclude),
        n_valid_unexcluded=n_before,
        n=len(man),
        n_vehicle_day=int(man.vehicle_day.nunique()),
        flag_gap300=int(man.flag_gap300.sum()),
        flag_jump200=int(man.flag_jump200.sum()),
        manifest_sha256=sha256(a.out + ".csv"),
    )
    Path(a.out + ".json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: meta[k] for k in ("n", "n_vehicle_day", "manifest_sha256")}))


if __name__ == "__main__":
    main()
