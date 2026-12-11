"""Travel time of every road segment of the history routes (HTMM meta paths).

HTMM (Sensors 2022, Section 3.4.2) needs, for every historical route, the enter and leave
time of each segment. The history parquet written by ``build_pseudo_gt.py`` has the route and
the route position of every matched GPS point but not the times. This script takes the GPS
points again from the trips file, thins them exactly as the history build did (same ``--dt``,
read from the history's JSON), and interpolates the segment times (Eq. 1-2,
``hmm_hist.baselines.htmm_times``). No matching is run again.

Output: ``<history>.ttime.parquet`` (columns ``trip_id``, ``tt`` = seconds per route position,
float32) next to the history file, plus a ``.json`` with the inputs. ``load_history`` picks
the sidecar up automatically; only the HTMM preset reads it.

    uv run python scripts/build_history_times.py \
        --hist data/pgt/porto-trips-x800-hist-2014-01_2014-04-s0-dt120.parquet --workers 10
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from hmm_hist.baselines.htmm_times import travel_times
from hmm_hist.data import Trip, sparsify_interval, uniform_times, unlock_test_range
from hmm_hist.realdata import load_graph, times_path
from hmm_hist.runner import git_info, progress

_G = {}


def _init(graph_path):
    _G["g"] = load_graph(graph_path)


def _work(row):
    tid, route, starts, pos, x, y, dur, t, dt = row
    xy = np.column_stack([x, y])
    times = np.asarray(t, dtype=float) if t is not None else uniform_times(len(xy), dur)
    if dt > 0:
        kept = sparsify_interval(Trip(tid, xy, t=times), dt)
        xy, times = kept.xy, kept.t
    if len(xy) != len(pos):
        return tid, None  # the trips file is not the one the history was built from
    tt = travel_times(_G["g"], route, starts, pos, xy, times)
    return tid, tt.astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hist", required=True, help="history parquet from build_pseudo_gt.py")
    ap.add_argument("--graph", default="", help="default: the graph in the history's JSON")
    ap.add_argument("--trips", default="", help="default: the trips file in the history's JSON")
    ap.add_argument("--prereg", default="", help="protocol file to hash (optional)")
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()

    meta = json.loads(Path(a.hist).with_suffix(".json").read_text())["args"]
    graph, trips, dt = a.graph or meta["graph"], a.trips or meta["trips"], float(meta["dt"])
    unlock_test_range(meta["start"], meta["end"], a.prereg or None)  # same lock as the build

    hp = pd.read_parquet(a.hist, columns=["trip_id", "route", "seg_starts", "point_pos"])
    raw = pd.read_parquet(trips, filters=[("trip_id", "in", hp.trip_id.tolist())])
    raw = raw.set_index("trip_id").loc[hp.trip_id]
    dur = (
        pd.to_datetime(raw.end, errors="coerce") - pd.to_datetime(raw.start, errors="coerce")
    ).dt.total_seconds()
    ts = raw.t if "t" in raw.columns else [None] * len(raw)
    rows = [
        (*r, dt)
        for r in zip(
            hp.trip_id, hp.route, hp.seg_starts, hp.point_pos, raw.x, raw.y, dur, ts, strict=True
        )
    ]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(graph,)) as ex:
        out = list(progress(ex.map(_work, rows, chunksize=256), len(rows), f"ttime {a.hist}"))
    bad = [tid for tid, tt in out if tt is None]
    if bad:
        raise SystemExit(f"{len(bad)} trips do not match the history (first: {bad[:5]})")
    dst = times_path(a.hist)
    tab = pa.table({"trip_id": [tid for tid, _ in out], "tt": [tt for _, tt in out]})
    pq.write_table(tab, str(dst) + ".tmp")
    Path(str(dst) + ".tmp").replace(dst)
    allt = np.concatenate([tt for _, tt in out])
    info = dict(
        hist=a.hist,
        graph=graph,
        trips=trips,
        dt=dt,
        n_trips=len(out),
        n_positions=int(len(allt)),
        nan_share=float(np.isnan(allt).mean()),
        zero_share=float((allt == 0).mean()),
        negative=int((allt < 0).sum()),
        tt_p50=float(np.nanmedian(allt)),
        wall_seconds=time.time() - t0,
        git=git_info(Path(__file__).resolve().parents[1]),
    )
    dst.with_suffix(".json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
