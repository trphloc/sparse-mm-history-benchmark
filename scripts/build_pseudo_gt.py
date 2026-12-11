"""Match dense taxi trips with the original HMM (T-SP) to get pseudo-GT routes.

The result is *pseudo* ground truth (matcher output on dense GPS), used both as history
routes (history months) and as reference routes (dev/test months). It is not independent
ground truth.

    HMM_DATASET=porto uv run python scripts/build_pseudo_gt.py --start 2014-05-01 \
        --end 2014-06-01 --sample 2000 --out data/pgt/porto-trips-x800-dev-2014-05-s2000.parquet
"""

import argparse
import hashlib
import json
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from hmm_hist.data import Trip, sparsify_interval, uniform_times, unlock_test_range
from hmm_hist.datasets import get as get_dataset
from hmm_hist.matcher import PGT_ROUTE_EXTRA, Matcher, pgt_config
from hmm_hist.runner import progress

_M = {}


def _init(graph_path, cfg):
    with open(graph_path, "rb") as f:
        g = pickle.load(f)
    _M["m"] = Matcher(g, cfg)


def _work(row):
    tid, x, y, dur, t, dt = row
    xy = np.column_stack([x, y])
    n_in = len(xy)
    times = np.asarray(t, dtype=float) if t is not None else uniform_times(len(xy), dur)
    if dt > 0:  # match the history trip after sparsifying it to the level's interval
        kept = sparsify_interval(Trip(tid, xy, t=times), dt)
        xy, times = kept.xy, kept.t
    gaps = np.diff(times) if len(times) > 1 else np.array([np.nan])
    _M["m"].router.clear()  # searches are not reused across trips; keeps worker memory flat
    t0 = time.perf_counter()
    res = _M["m"].match(xy)
    return dict(
        trip_id=tid,
        route=np.asarray(res.route, dtype=np.int32),
        seg_starts=np.asarray(res.seg_starts, dtype=np.int32),
        point_pos=np.asarray([-1 if p is None else p for p in res.point_pos], dtype=np.int32),
        n_segments=res.n_segments,
        n_in=n_in,
        n_used=len(xy),
        dt_p50=float(np.median(gaps)),
        dt_p95=float(np.percentile(gaps, 95)),
        n_no_cand=res.n_no_candidate,
        sec=time.perf_counter() - t0,
    )


def read_ids(path: str, top: int = 0) -> pd.Series:
    """trip_id of a pgt parquet, or of a ranked manifest CSV (``rank < top`` when top > 0)."""
    if path.endswith(".csv"):
        m = pd.read_csv(path)
        if top:
            m = m[m["rank"] < top]
        return m.trip_id
    if top:
        raise ValueError("--top needs a ranked manifest CSV")
    return pd.read_parquet(path, columns=["trip_id"]).trip_id


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", default="data/porto/porto_drive.pkl")
    ap.add_argument("--trips", default="data/porto/trips.parquet")
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--prereg", default="", help="protocol file to hash (optional)")
    ap.add_argument("--sample", type=int, default=0, help="random sample size (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-points", type=int, default=5)
    ap.add_argument(
        "--dt", type=float, default=0.0, help="sparsify to this interval (s) before matching"
    )
    ap.add_argument(
        "--ids-from", default="", help="only trips in this pgt parquet or manifest CSV (trip_id)"
    )
    ap.add_argument("--top", type=int, default=0, help="with a ranked manifest: ranks < top only")
    ap.add_argument(
        "--route-extra", type=float, default=PGT_ROUTE_EXTRA, help="connector limit extra (m)"
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()

    prereg_hash = unlock_test_range(a.start, a.end, a.prereg or None)

    df = pd.read_parquet(a.trips)
    st = pd.to_datetime(df.start, errors="coerce")
    df = df[(st >= a.start) & (st < a.end) & (df.n >= a.min_points)]
    if a.ids_from:  # restrict to the trips of another pgt file or of an H1-v2 manifest
        df = df[df.trip_id.isin(read_ids(a.ids_from, a.top))]
    if a.sample:
        df = df.sample(n=min(a.sample, len(df)), random_state=a.seed)
    df = df.sort_values("trip_id")
    cfg = pgt_config(a.route_extra)
    dur = (
        pd.to_datetime(df.end, errors="coerce") - pd.to_datetime(df.start, errors="coerce")
    ).dt.total_seconds()
    exact = "t" in df.columns  # the trips parquet has exact per-point times
    ts = df.t if exact else [None] * len(df)
    rows = [(*r, a.dt) for r in zip(df.trip_id, df.x, df.y, dur, ts, strict=True)]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.graph, cfg)) as ex:
        out = list(progress(ex.map(_work, rows, chunksize=64), len(rows), f"pgt {a.out}"))
    res = pd.DataFrame(out).merge(df[["trip_id", "taxi_id", "start", "n"]], on="trip_id")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(res, preserve_index=False), a.out + ".tmp")
    os.replace(a.out + ".tmp", a.out)  # .json (written after) marks completion
    meta = dict(
        args=vars(a),
        dataset=get_dataset().name,
        times=get_dataset().times if exact else "approximate (uniform over trip duration)",
        matcher=asdict(cfg),
        graph_sha256=hashlib.sha256(Path(a.graph).read_bytes()).hexdigest(),
        n=len(res),
        broken_frac=float((res.n_segments > 1).mean()),
        ids_from_sha256=(
            hashlib.sha256(Path(a.ids_from).read_bytes()).hexdigest() if a.ids_from else None
        ),
        prereg_sha256=prereg_hash,
        wall_sec=time.time() - t0,
    )
    Path(a.out).with_suffix(".json").write_text(json.dumps(meta, indent=2, default=str))
    print(json.dumps({k: meta[k] for k in ("n", "broken_frac", "wall_sec")}))


if __name__ == "__main__":
    main()
