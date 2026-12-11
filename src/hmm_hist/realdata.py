"""Loading helpers for the real-data (taxi) experiments."""

from __future__ import annotations

import pickle
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from .data import Trip, uniform_times
from .graph import RoadGraph
from .history import HistoryIndex


def load_graph(path: str) -> RoadGraph:
    with open(path, "rb") as f:
        return pickle.load(f)


def graph_crs(g: RoadGraph) -> str:
    """Projection of a real-data graph (stored by ``scripts/build_graph.py``)."""
    if not str(g.crs).upper().startswith("EPSG:"):
        raise ValueError("graph has no stored CRS; rebuild it with scripts/build_graph.py")
    return g.crs


def history_pieces(pgt: pd.DataFrame) -> list[np.ndarray]:
    """Split each pseudo-GT route at lattice breaks; keep connected pieces of >= 2 edges."""
    out = []
    for route, starts in zip(pgt.route, pgt.seg_starts, strict=True):
        b = [*starts.tolist(), len(route)]
        out.extend(route[b[i] : b[i + 1]] for i in range(len(starts)) if b[i + 1] - b[i] > 1)
    return out


def times_path(hist_path: str) -> Path:
    """Sidecar with the travel time of every route position (scripts/build_history_times.py)."""
    return Path(hist_path).with_suffix(".ttime.parquet")


def history_times(path: str | Path, hp: pd.DataFrame) -> np.ndarray:
    """Travel times aligned with ``history_pieces(hp)``, concatenated (HTMM baseline)."""
    tt = pd.read_parquet(path, columns=["trip_id", "tt"]).set_index("trip_id").tt
    out = []
    for tid, route, starts in zip(hp.trip_id, hp.route, hp.seg_starts, strict=True):
        x = np.asarray(tt.at[tid], dtype=np.float32)
        if len(x) != len(route):
            raise ValueError(f"{path}: trip {tid} has {len(x)} times for {len(route)} edges")
        b = [*starts.tolist(), len(route)]
        out.extend(x[b[i] : b[i + 1]] for i in range(len(starts)) if b[i + 1] - b[i] > 1)
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def load_history(
    g: RoadGraph, path: str, dmax: float, frac: float = 1.0, seed: int = 0, by: str = "random"
) -> HistoryIndex:
    """History from pseudo-GT; ``frac`` < 1 keeps a random share or the most recent share."""
    hp = pd.read_parquet(path, columns=["trip_id", "route", "seg_starts", "start"])
    if frac < 1:
        if by == "recent":
            hp = hp.sort_values("trip_id").tail(int(round(frac * len(hp))))
        else:
            hp = hp.sample(frac=frac, random_state=seed)
    h = HistoryIndex(g, history_pieces(hp), dmax=dmax)
    tp = times_path(path)
    if tp.is_file():  # read only if a method needs it (HTMM), see HistoryIndex.load_times
        keep = hp[["trip_id", "seg_starts"]].assign(route=hp.route.map(len).map(range))
        h.ttime_loader = partial(history_times, tp, keep)
    return h


def load_dev(dev_path: str, trips_path: str, part: str = "all", n: int = 0, ids=None) -> list[Trip]:
    """Unbroken pseudo-GT dev trips, ordered by trip id.

    Point times come from the ``t`` column when the trips file has it (exact; Porto: start +
    15 s per point);
    otherwise they are approximated by ``uniform_times``.

    ``part``: "A" = even positions (tuning), "B" = odd positions (reporting), "all" = both.
    ``ids``: keep only these trip ids (H1-v2 manifest); trips with a broken reference are still
    dropped here and reported as unknown by the analysis.
    """
    dv = pd.read_parquet(dev_path)
    if ids is not None:
        dv = dv[dv.trip_id.isin(set(ids))]
    dv = dv[dv.n_segments == 1].sort_values("trip_id").reset_index(drop=True)
    if part == "A":
        dv = dv.iloc[0::2]
    elif part == "B":
        dv = dv.iloc[1::2]
    if n:
        dv = dv.head(n)
    raw = pd.read_parquet(trips_path, filters=[("trip_id", "in", dv.trip_id.tolist())])
    raw = raw.set_index("trip_id")
    dur = (
        pd.to_datetime(raw.end, errors="coerce") - pd.to_datetime(raw.start, errors="coerce")
    ).dt.total_seconds()
    exact = "t" in raw.columns  # trips parquet with exact per-point times

    def times(tid):
        if exact:
            return np.asarray(raw.at[tid, "t"], dtype=float)
        return uniform_times(len(raw.at[tid, "x"]), dur.get(tid))

    return [
        Trip(
            trip_id=int(r.trip_id),
            xy=np.column_stack([raw.at[r.trip_id, "x"], raw.at[r.trip_id, "y"]]),
            t=times(r.trip_id),
            route=r.route.tolist(),
            point_pos=[int(p) for p in r.point_pos],
            vehicle=int(r.taxi_id),
        )
        for r in dv.itertuples()
    ]


def parse_levels(d: str = "", dt: str = "") -> list[tuple[str, float]]:
    """Sparsity levels: ``dt`` (seconds, main axis) or ``d`` (keep 1 in d points)."""
    if dt:
        return [("dt", float(x)) for x in dt.split(",")]
    return [("d", int(x)) for x in d.split(",")]


def load_histories(
    g: RoadGraph, levels, hist: str, hist_pattern: str, dmax: float, **kw
) -> HistoryIndex | dict:
    """One history for all levels, or one per level from ``hist_pattern`` with {v}."""
    if not hist_pattern:
        return load_history(g, hist, dmax, **kw)
    return {
        f"{k}={v}": load_history(g, hist_pattern.format(v=int(v)), dmax, **kw) for k, v in levels
    }
