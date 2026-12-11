"""Run matcher presets over trips and sparsity levels; write results + manifest.

Outputs in ``outdir``:
* ``trips.parquet`` one row per (method, sparsity, trip): length/edge P,R,F, order-aware
  (weighted LCS) P,R,F (``ord_*``), mismatch, segments, time; with ``HMM_SAVE_ROUTES=1`` (or
  ``run_real.py --save-routes``) also the ordered predicted and reference edge ids.
* ``gaps.parquet``  one row per (method, sparsity, trip, gap between kept points): whether
  the chosen connector equals the reference sub-route, the oracle stratum (S1 route seen in
  history / S2 pair seen, route not / S3 pair unseen / same edge), support N of the
  reference endpoints, and lattice diagnostics (reference edge among candidates at each
  end, reference sub-route among the choosable connectors). Post-hoc analysis only.
* ``manifest.json`` commit, dirty flag, config, versions, machine, timings.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from .data import Trip, _subset, sparsify_every, sparsify_interval
from .graph import RoadGraph
from .history import HistoryIndex
from .matcher import Matcher, MatcherConfig, MatchResult
from .metrics import edge_prf, length_prf, order_prf, route_mismatch_fraction
from .routing import Router


def stratum(hist: HistoryIndex | None, route: list[int], p0: int, p1: int) -> tuple[str, int]:
    ea, eb = route[p0], route[p1]
    if p0 == p1 or ea == eb:
        return "same", 0
    if hist is None:
        return "nohist", 0
    st = hist.query(ea, eb)
    if st.N == 0:
        return "S3", 0
    return ("S1" if tuple(route[p0 + 1 : p1]) in st.routes else "S2"), st.N


def evaluate(
    graph: RoadGraph,
    hist: HistoryIndex | None,
    trip: Trip,
    res: MatchResult,
    coverage: list[dict] | None = None,
) -> tuple[dict, list[dict]]:
    gt = trip.route or []
    lp, lr, lf = length_prf(graph, res.route, gt)
    op, orr, of = order_prf(graph, res.route, gt)
    ep, er, ef = edge_prf(res.route, gt)
    row = dict(
        len_p=lp,
        len_r=lr,
        len_f=lf,
        ord_p=op,
        ord_r=orr,
        ord_f=of,
        edge_p=ep,
        edge_r=er,
        edge_f=ef,
        rmf=route_mismatch_fraction(graph, res.route, gt),
        n_points=len(trip),
        n_segments=res.n_segments,
        n_no_cand=res.n_no_candidate,
        failed=res.failed,
        mean_conns=float(np.mean(res.connector_counts)) if res.connector_counts else 0.0,
    )
    if os.environ.get("HMM_SAVE_ROUTES") == "1":  # amendment 05: keep ordered edge ids
        row["route_pred"] = [int(e) for e in res.route]
        row["route_ref"] = [int(e) for e in gt]
    gaps = []
    cov = {c["k"]: c for c in coverage or []}
    if trip.point_pos is not None:
        chosen = {(g.t0, g.t1): g for g in res.gaps}
        for k in range(len(trip) - 1):
            p0, p1 = trip.point_pos[k], trip.point_pos[k + 1]
            if p0 is None or p1 is None or p0 < 0 or p1 < 0 or p1 < p0:
                continue  # reference has no edge for this point
            s, N = stratum(hist, gt, p0, p1)
            g = chosen.get((k, k + 1))
            ref = gt[p0 : p1 + 1]
            ok = g is not None and tuple(g.conn.edges) == tuple(ref)
            gf = length_prf(graph, list(g.conn.edges), ref)[2] if g is not None else 0.0
            src = ",".join(sorted(g.conn.sources)) if g is not None else ""
            c = cov.get(k, {})
            gaps.append(
                dict(
                    k=k,
                    stratum=s,
                    N=N,
                    correct=ok,
                    gap_f=gf,
                    conn_src=src,
                    cand_a=c.get("cand_a"),
                    cand_b=c.get("cand_b"),
                    conn_hit=c.get("conn_hit"),
                    n_conn=c.get("n_conn"),
                )
            )
    return row, gaps


# ----------------------------------------------------------------------- worker plumbing
_W: dict = {}


def level_key(level: tuple[str, float]) -> str:
    return f"{level[0]}={level[1]}"


def _init(graph, hists: dict, cfgs):
    """hists: level key -> HistoryIndex | None (one history per sparsity level)."""
    _W["graph"], _W["hists"] = graph, hists
    router = Router(graph)  # shared: all presets reuse the same shortest-path searches
    _W["router"] = router
    _W["matchers"] = {
        (lv, c.name): Matcher(graph, c, h if c.uses_history else None, router)
        for lv, h in hists.items()
        for c in cfgs
        if h is not None or not c.uses_history
    }
    for m in _W["matchers"].values():  # FMM library (Docker only): load network/UBODT once,
        m.prepare()  # here in the parent, so forked workers share it instead of each loading it


# E2 masks (scripts/e2_masks.py): (trip_id, mask_id) -> kept point indices. Set by run_real.py
# --masks before the workers fork; a level ("mk", mask_id) then keeps exactly those points.
MASKS: dict[tuple[int, int], list[int]] = {}


def _sparsify(trip: Trip, level: tuple[str, float]) -> Trip | None:
    kind, v = level
    if kind == "mk":  # None: no such mask for this trip (dropped by e2_masks.py), job skipped
        idx = MASKS.get((int(trip.trip_id), int(v)))
        return None if idx is None else _subset(trip, list(idx), {"mask_id": int(v)})
    return sparsify_every(trip, int(v)) if kind == "d" else sparsify_interval(trip, float(v))


def _work(args):
    trip, level, names = args
    st = _sparsify(trip, level)
    if st is None:
        return []
    _W["router"].clear()  # searches are only reused within one (trip, level) job
    lv = level_key(level)
    for h in _W["hists"].values():
        if h is not None:
            h._cache.clear()  # per job: RAM bounded by one job, never emptied mid-job
            if h.fp is not None:
                h.fp.clear()
            if h.hp is not None:
                h.hp.clear()
    out = []
    for name in names:
        m = _W["matchers"][(lv, name)]
        t0 = time.perf_counter()
        res = m.match(st.xy, st.t)
        dt = time.perf_counter() - t0
        cov = m.coverage(st.xy, res, st.route, st.point_pos, st.t) if st.point_pos else None
        row, gaps = evaluate(_W["graph"], _W["hists"][lv], st, res, cov)
        base = dict(method=name, level=lv, trip_id=trip.trip_id)
        out.append(({**base, **row, "seconds": dt}, [{**base, **g} for g in gaps]))
    return out


def progress(items, total: int, label: str, every: float = 0.05):
    """Yield items unchanged; print done/total, elapsed and ETA to stderr every ~5%."""
    t0 = time.time()
    step = max(1, int(total * every))
    for i, x in enumerate(items, 1):
        if i % step == 0 or i == total:
            el = time.time() - t0
            eta = el / i * (total - i)
            print(
                f"[{time.strftime('%H:%M:%S')}] {label}: {i}/{total} ({100 * i / total:.0f}%), "
                f"elapsed {el / 60:.1f} min, ~{eta / 60:.1f} min left",
                file=sys.stderr,
                flush=True,
            )
        yield x


def git_info(repo: Path) -> dict:
    def run(*a):
        return subprocess.run(a, cwd=repo, capture_output=True, text=True).stdout.strip()

    return dict(
        commit=run("git", "rev-parse", "HEAD"), dirty=bool(run("git", "status", "--porcelain"))
    )


def run_experiment(
    graph: RoadGraph,
    hist: HistoryIndex | None | dict,
    trips: list[Trip],
    methods: list[MatcherConfig],
    levels: list[tuple[str, float]],
    outdir: str | os.PathLike,
    config: dict,
    workers: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    names = [m.name for m in methods]
    jobs = [(t, lv, names) for lv in levels for t in trips]
    t0 = time.time()
    hists = hist if isinstance(hist, dict) else {level_key(lv): hist for lv in levels}
    _init(graph, hists, methods)  # forked workers inherit this state copy-on-write
    label = f"run_experiment {outdir.name}"
    if workers <= 1:
        results = list(progress(map(_work, jobs), len(jobs), label))
    else:
        ctx = multiprocessing.get_context("fork")
        chunk = max(1, len(jobs) // (workers * 8))
        recycle = int(os.environ.get("HMM_WORKER_RECYCLE", "0"))
        if recycle > 0:
            # Replace each worker after `recycle` chunks: worker memory grows slowly over a long
            # run (copy-on-write and heap growth, seen with HTMM). Jobs are
            # independent and caches are cleared per job, so results do not change.
            with ctx.Pool(workers, maxtasksperchild=recycle) as pool:
                it = pool.imap(_work, jobs, chunksize=chunk)
                results = list(progress(it, len(jobs), label))
        else:
            with ProcessPoolExecutor(workers, mp_context=ctx) as ex:
                results = list(progress(ex.map(_work, jobs, chunksize=chunk), len(jobs), label))
    trip_rows = [r for res in results for r, _ in res]
    gap_rows = [g for res in results for _, gs in res for g in gs]
    df_t, df_g = pd.DataFrame(trip_rows), pd.DataFrame(gap_rows)
    df_t.to_parquet(outdir / "trips.parquet")
    df_g.to_parquet(outdir / "gaps.parquet")
    manifest = dict(
        worker_recycle=int(os.environ.get("HMM_WORKER_RECYCLE", "0")),
        save_routes=os.environ.get("HMM_SAVE_ROUTES") == "1",
        config=config,
        methods=[asdict(m) for m in methods],
        levels=levels,
        n_trips=len(trips),
        history_trips={k: (h.n_trips if h else 0) for k, h in hists.items()},
        history_dmax={k: (h.dmax if h else None) for k, h in hists.items()},
        workers=workers,
        wall_seconds=time.time() - t0,
        git=git_info(Path(__file__).resolve().parents[2]),
        python=sys.version,
        numpy=np.__version__,
        machine=platform.platform(),
        started=time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t0)),
    )
    (outdir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    return df_t, df_g


def summarize(df_t: pd.DataFrame, df_g: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    trip = (
        df_t.groupby(["level", "method"])
        .agg(
            len_f=("len_f", "mean"),
            edge_f=("edge_f", "mean"),
            rmf=("rmf", "mean"),
            broken=("n_segments", lambda s: float((s > 1).mean())),
            sec=("seconds", "mean"),
        )
        .reset_index()
    )
    gaps = (
        df_g[df_g.stratum != "same"]
        .groupby(["level", "method", "stratum"])
        .agg(n=("correct", "size"), exact=("correct", "mean"), gap_f=("gap_f", "mean"))
        .reset_index()
    )
    return trip, gaps
