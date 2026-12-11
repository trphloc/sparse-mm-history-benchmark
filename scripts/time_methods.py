"""Cost of each method measured in isolation (for the paper's cost table).

Unlike run_real.py (where presets share search caches inside a job), every (method, trip)
here starts cold: a fresh Router and an empty history query cache. Also reports history
index build time and memory per level, and the time spent in history queries.

    uv run python scripts/time_methods.py --configs runs/x/tune/best.json --dt 30,60,120,300 \
        --hist-pattern "data/pgt/porto-trips-x800-hist-...-dt{v}.parquet" --n 30 --out runs/x/cost.md

Cost table of the paper: ``--test`` reads the test month (HMM_HIST_CONFIRM=1; timing
only, no scores), ``--ids-file`` takes trips in the order of a sample CSV (``trip_id``) and keeps
the first ``--n``, ``--warm`` keeps one Router and the history caches per worker across trips, and
a JSON manifest next to ``--out`` records wall clock (throughput), the cgroup ``memory.peak`` of
the whole process tree and input hashes. History is loaded only if a selected method uses it.

``--configs`` takes several files separated by commas (a method in two files must have the same
config). FMM / ST-M (FMM library, Docker image only) are loaded once in the parent before the
workers fork, so the per-trip time excludes reading the UBODT; that load time is reported apart.
"""

import argparse
import hashlib
import json
import multiprocessing
import os
import platform
import resource
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from hmm_hist.baselines.fp_forest import fp_index_for
from hmm_hist.baselines.htmm import hp_index_for
from hmm_hist.data import unlock_test
from hmm_hist.matcher import EXT_DECODERS, Matcher, config_from_dict
from hmm_hist.realdata import load_dev, load_graph, load_history, parse_levels
from hmm_hist.routing import Router
from hmm_hist.runner import _sparsify, level_key

_S: dict = {}


def _timed(fn, spent):
    def wrapper(*a):
        t0 = time.perf_counter()
        r = fn(*a)
        spent[0] += time.perf_counter() - t0
        return r

    return wrapper


def _time(job):
    level, k, name = job
    g, hist, cfg = _S["g"], _S["hists"].get(level_key(level)), _S["cfgs"][name]
    warm = _S.get("warm", False)
    trip = _sparsify(_S["trips"][k], level)
    spent = [0.0]
    if hist is not None:
        if not warm:
            hist._cache.clear()
        q = hist.query

        def timed(a, b):
            t0 = time.perf_counter()
            r = q(a, b)
            spent[0] += time.perf_counter() - t0
            return r

        hist.query = timed
        if cfg.decoder == "fp":  # FP-M looks history up through its own index
            fp = fp_index_for(hist)
            if not warm:
                fp.clear()
            fp.freq, fp.best_path = _timed(fp.freq, spent), _timed(fp.best_path, spent)
        if cfg.decoder == "htmm":  # HTMM looks history up through its own index
            hp = hp_index_for(hist)
            if not warm:
                hp.clear()
            hp.paths = _timed(hp.paths, spent)
    if warm:  # one Router per worker process, reused across trips
        router = _S.setdefault("router", Router(g))
    else:
        router = Router(g)
    m = Matcher(g, cfg, hist if cfg.uses_history else None, router)
    t0 = time.perf_counter()
    m.match(trip.xy, trip.t)  # times as in runner.py (ST-M bounds its path search by them)
    dt = time.perf_counter() - t0
    if hist is not None:
        del hist.query  # back to the class method
        if cfg.decoder == "fp":
            del hist.fp.freq, hist.fp.best_path
        if cfg.decoder == "htmm":
            del hist.hp.paths
    return dict(
        level=level_key(level),
        method=name,
        trip=k,
        trip_id=_S["trips"][k].trip_id,
        points=len(trip),
        sec=dt,
        hist_query_sec=spent[0],
        # peak RSS of this worker so far (Linux: KiB), includes pages shared through fork
        rss_peak_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )


def _cgroup_peak_mb() -> float | None:
    """memory.peak of this process's cgroup (systemd scope or container), in MiB."""
    try:
        rel = Path("/proc/self/cgroup").read_text().strip().split("::")[-1]
        f = Path("/sys/fs/cgroup") / rel.lstrip("/") / "memory.peak"
        if not f.is_file():
            f = Path("/sys/fs/cgroup/memory.peak")
        return int(f.read_text()) / 2**20
    except (OSError, ValueError):
        return None


def _sha(path: str) -> str | None:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if path else None


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", default="data/porto/porto_drive.pkl")
    ap.add_argument("--trips", default="data/porto/trips.parquet")
    ap.add_argument("--dev", default="data/pgt/porto-trips-x800-dev-2014-05-s2000.parquet")
    ap.add_argument("--configs", required=True)
    ap.add_argument("--d", default="")
    ap.add_argument("--dt", default="")
    ap.add_argument("--hist", default="")
    ap.add_argument("--hist-pattern", default="")
    ap.add_argument("--dmax", type=float, default=3000.0)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--only", default="", help="comma list of methods to time (default: all)")
    ap.add_argument("--test", action="store_true", help="read the test month (timing only)")
    ap.add_argument("--prereg", default="", help="protocol file to hash (optional)")
    ap.add_argument("--ids-file", default="", help="sample CSV (trip_id), trips taken in order")
    ap.add_argument("--warm", action="store_true", help="keep Router and caches across trips")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    prereg_hash = unlock_test(a.prereg or None) if a.test else None
    if a.test:
        meta = Path(a.dev).with_suffix(".json")
        if not meta.is_file() or json.loads(meta.read_text()).get("prereg_sha256") != prereg_hash:
            raise ValueError("test pseudo-GT was not built with this protocol file")
    cfgs: dict = {}
    for f in a.configs.split(","):
        for k, v in json.load(open(f)).items():
            c = config_from_dict(v)  # newer files also write default-valued fields
            if k in cfgs and cfgs[k] != c:
                raise SystemExit(f"{k}: different configs in {a.configs}")
            cfgs[k] = c
    if a.only:
        cfgs = {k: cfgs[k] for k in a.only.split(",")}
    need_hist = any(c.uses_history for c in cfgs.values())
    t_start = time.perf_counter()
    g = load_graph(a.graph)
    levels = parse_levels(a.d, a.dt)
    hists, build = {}, []
    for lv in levels if need_hist else []:
        path = a.hist_pattern.format(v=int(lv[1])) if a.hist_pattern else a.hist
        t0 = time.perf_counter()
        h = load_history(g, path, a.dmax)
        sec = time.perf_counter() - t0
        arrays = (h.edges, h.trip_ptr, h.occ_trip, h.occ_pos, h.occ_ptr, h.cum)
        mb = sum(x.nbytes for x in arrays) / 2**20
        hists[level_key(lv)] = h
        build.append(
            dict(
                level=level_key(lv),
                history_pieces=h.n_trips,
                edge_occurrences=len(h.edges),
                load_build_sec=sec,
                index_mb=mb,
            )
        )
    ext_load = []
    for k, c in cfgs.items():  # FMM library: load network / UBODT once, shared by the workers
        if c.decoder in EXT_DECODERS:
            t0 = time.perf_counter()
            Matcher(g, c, None, Router(g)).prepare()
            ext_load.append(f"{k} {time.perf_counter() - t0:.1f} s")
    if any(c.decoder == "htmm" for c in cfgs.values()):
        for h in hists.values():  # HTMM travel times: read once here, shared by the workers
            hp_index_for(h)
    if a.ids_file:
        order = pd.read_csv(a.ids_file, dtype={"trip_id": str}).trip_id.tolist()
        order = order[: a.n] if a.n else order
        dtype = type(pd.read_parquet(a.dev, columns=["trip_id"]).trip_id.iloc[0])
        want = [dtype(t) for t in order]
        got = {t.trip_id: t for t in load_dev(a.dev, a.trips, "all", 0, want)}
        missing = [t for t in want if t not in got]
        if missing:
            raise ValueError(f"{len(missing)} sample trips lack a resolvable reference")
        trips = [got[t] for t in want]
    else:
        trips = load_dev(a.dev, a.trips, "B", a.n)
    setup_sec = time.perf_counter() - t_start
    _S.update(g=g, hists=hists, cfgs=cfgs, trips=trips, warm=a.warm)
    jobs = [(lv, k, n) for lv in levels for k in range(len(trips)) for n in cfgs]
    t_run = time.perf_counter()
    if a.workers > 1:
        ctx = multiprocessing.get_context("fork")
        with ProcessPoolExecutor(a.workers, mp_context=ctx) as ex:
            rows = list(ex.map(_time, jobs, chunksize=1 if a.warm else 4))
    else:
        rows = [_time(j) for j in jobs]
    wall = time.perf_counter() - t_run
    df = pd.DataFrame(rows)
    tab = df.groupby(["level", "method"]).agg(
        sec_p50=("sec", "median"),
        sec_p95=("sec", lambda s: s.quantile(0.95)),
        sec_mean=("sec", "mean"),
        hist_query_share=("hist_query_sec", "sum"),
        rss_peak_mb=("rss_peak_mb", "max"),
    )
    tab["hist_query_share"] = tab.hist_query_share / df.groupby(["level", "method"]).sec.sum()
    order = sorted({r["level"] for r in rows}, key=lambda s: float(s.split("=")[1]))
    tab = tab.reindex(pd.MultiIndex.from_product([order, list(cfgs)])).dropna(how="all")
    out = [
        "# Cost per method (measured in isolation, cold cache per trip)",
        "",
        f"- {len(trips)} trips {'test (sample ' + a.ids_file + ')' if a.ids_file else 'dev part B'}; "
        f"{a.workers} processes; cache {'warm' if a.warm else 'cold'}; machine {platform.platform()}.",
        f"- Wall-clock {wall:.1f} s cho {len(jobs)} job ({len(jobs) / wall:.2f} job/s); "
        f"loading graph/history/trips {setup_sec:.1f} s; "
        f"memory.peak {_cgroup_peak_mb() or float('nan'):.0f} MiB.",
        "- `hist_query_share`: share of matching time spent in history queries (counts built on demand).",
        "- `rss_peak_mb`: peak RSS of the worker process (includes pages shared through fork).",
        *(
            [
                f"- FMM library loaded once before fork (not in the per-trip time): "
                f"{'; '.join(ext_load)}."
            ]
            if ext_load
            else []
        ),
        "",
        tab.to_markdown(floatfmt=".3f"),
        "",
        "## History index per level",
        "",
        pd.DataFrame(build).to_markdown(index=False, floatfmt=".2f"),
    ]
    Path(a.out).write_text("\n".join(out) + "\n")
    df.to_parquet(Path(a.out).with_suffix(".parquet"))
    man = dict(
        started=time.strftime("%Y-%m-%d %H:%M:%S"),
        commit=_git("rev-parse", "--short", "HEAD"),
        dirty=bool(_git("status", "--porcelain", "--untracked-files=no")),
        methods=list(cfgs),
        levels=[level_key(lv) for lv in levels],
        n_trips=len(trips),
        jobs=len(jobs),
        workers=a.workers,
        warm=a.warm,
        wall_sec=wall,
        setup_sec=setup_sec,
        ext_load=ext_load,
        memory_peak_mb=_cgroup_peak_mb(),
        memory_max=os.environ.get("COST_MEMORY_MAX"),
        prereg_sha256=prereg_hash,
        ids_file=a.ids_file or None,
        ids_sha256=_sha(a.ids_file),
        configs_sha256={f: _sha(f) for f in a.configs.split(",")},
        platform=platform.platform(),
        loadavg=os.getloadavg(),
    )
    Path(a.out).with_suffix(".json").write_text(json.dumps(man, indent=1) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
