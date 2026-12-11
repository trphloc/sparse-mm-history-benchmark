"""Tune every method with the same budget on dev part A; write best configs as JSON.

Stage 1: the original HMM (T-SP) over sigma x beta (24 configs).
Stage 2: with T-SP's best sigma/beta as the shared base, each history method gets 24
configs of its own history parameters (L0 and L1 have none). Selection criterion, fixed in
advance: mean length-F over all trips and all sparsity levels.

    HMM_DATASET=porto uv run python scripts/tune_real.py --out runs/tune --dev-n 300 \
        --dt 30,60,120,180,240,300 \
        --hist-pattern "data/pgt/porto-trips-x800-hist-2014-01_2014-04-s0-dt{v}.parquet"

Partial runs:
* ``--only FMM,ST-M`` tunes only the named methods in stage 2 (FMM/ST-M need the Docker image);
  ``--only T-SP`` runs stage 1 only.
* ``--ext-rt`` adds reverse_tolerance {0, 0.1, 0.3} to the FMM/ST-M grids (72 configs each).
* ``--base-from runs/x/tune/best.json`` skips stage 1 and takes T-SP (sigma, beta and its
  config) from that file, so earlier choices are reused exactly.
* ``--base-grid wide`` runs stage 1 on WIDE_BASE_GRID (36 configs; sensitivity, outside the
  equal 24-config budget).
"""

import argparse
import itertools
import json
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd

from hmm_hist.matcher import config_from_dict, preset
from hmm_hist.realdata import load_dev, load_graph, load_histories, parse_levels
from hmm_hist.runner import run_experiment

# Equal budget: every tuned method gets exactly 24 configurations (checked in main()).
# h_mode: mean and witness (an early small run always chose mean over min, and the
# hard selector L1 beat soft scoring, so the whole-route witness share is tried instead).
GRIDS = {
    "L2": {"lam0": [0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 12, 16], "h_mode": ["mean", "witness"]},
    "L2tau": {"lam0": [0.5, 1, 2, 4], "tau": [2, 5, 10], "h_mode": ["mean", "witness"]},
    "L3": {"lam0": [1, 2, 4, 8], "alpha": [0.1, 1, 10], "h_mode": ["mean", "witness"]},
    "Lalt": {"lam0": [1, 2, 4, 8], "alpha": [0.1, 1, 10], "h_mode": ["mean", "witness"]},
    # legacy EFM pipeline re-implemented (one edge per point, greedy): its own knobs
    "GREEDY-SP": {"heading_tol": [15, 20, 30, 45, 60, 90, 120, 180], "radius": [30, 50, 80]},
    "EFM-OLD": {"min_support": [1, 2, 5, 10, 15, 20], "heading_tol": [20, 30, 60, 180]},
    # external history baseline FP-Matching (MDM 2018): sigma of Eq. 1, beta of Eq. 2 and the
    # number of candidate segments k (the paper's own parameters); it ignores the T-SP base
    "FP-M": {"sigma": [5, 10, 20], "fp_beta": [0.25, 0.5, 1, 2], "max_cands": [3, 6]},
    # external history baseline HTMM (Sensors 2022): sigma and heading rate of Eq. 8 (per
    # radian), w_time of Eq. 7 (w_fre = 1 - w_time). The paper gives no values. Needs the
    # .ttime.parquet sidecars (build_history_times.py), so it runs only when named with --only.
    "HTMM": {"sigma": [5, 10, 20], "htmm_lam": [1, 4], "htmm_w_time": [0, 0.25, 0.5, 0.75]},
}
ON_REQUEST = ("HTMM",)  # in GRIDS (equal budget is checked) but tuned only with --only
# Classic baselines from the FMM library (baselines/fmm_ext.py; Docker image only, so they run
# only when named with --only). k candidates x search radius x GPS error (FMM); k x GPS error
# x max speed (ST-M, the library's STMATCH; radius 100 m, factor 1.5).
EXT_GRIDS = {
    "FMM": {"max_cands": [4, 8], "radius": [50, 100], "ext_gps_error": [5, 10, 20, 30, 50, 80]},
    "ST-M": {"max_cands": [4, 8], "ext_gps_error": [5, 10, 20, 30, 50, 80], "ext_vmax": [20, 40]},
}
# Second FMM/ST-M tuning (after the first dev run showed that the
# library default reverse_tolerance = 0 explains most of FMM's gap to T-SP): --ext-rt multiplies
# EXT_GRIDS by this axis (72 configs each, outside the equal 24-config budget; only gives the
# baselines more room). Value 0 repeats the first tuning exactly.
EXT_RT_AXIS = {"ext_reverse_tol": [0, 0.1, 0.3]}
BASE_GRID = {"sigma": [3, 5, 10, 20], "beta": [25, 50, 100, 200, 400, 800]}
# Sensitivity (after Porto chose a grid corner): wider sigma x beta, 36 configs.
WIDE_BASE_GRID = {"sigma": [1, 2, 3, 5, 10, 20], "beta": [5, 10, 25, 50, 200, 800]}
BUDGET = 24


def configs(name: str, grid: dict, base: dict) -> list:
    out = []
    for vals in itertools.product(*grid.values()):
        kw = dict(zip(grid.keys(), vals, strict=True))
        c = preset(name, **{**base, **kw})
        c.name = name + "|" + ",".join(f"{k}={v}" for k, v in kw.items())
        out.append(c)
    return out


def ext_rt(grids: dict) -> dict:
    """FMM/ST-M grids with the reverse_tolerance axis added (other methods unchanged)."""
    return {n: {**g, **EXT_RT_AXIS} if n in EXT_GRIDS else g for n, g in grids.items()}


def resume(stage_dir: Path, cfgs: list):
    """Reuse a finished stage (manifest written last) if it ran exactly these configs."""
    man = stage_dir / "manifest.json"
    if not man.exists():
        return None
    done = [m["name"] for m in json.loads(man.read_text())["methods"]]
    if done != [c.name for c in cfgs]:
        return None
    print(f"resume: reuse {stage_dir}", flush=True)
    return pd.read_parquet(stage_dir / "trips.parquet")


def best_of(df, prefix: str):
    """Highest mean length-F; ties broken by config name so the choice is deterministic."""
    s = df[df.method.str.startswith(prefix + "|") | (df.method == prefix)]
    m = s.groupby("method").len_f.mean().round(6)
    m = m.reset_index().sort_values(["len_f", "method"], ascending=[False, True])
    m = m.set_index("method").len_f
    return m.index[0], m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", default="data/porto/porto_drive.pkl")
    ap.add_argument("--trips", default="data/porto/trips.parquet")
    ap.add_argument("--hist", default="")
    ap.add_argument("--dev", default="data/pgt/porto-trips-x800-dev-2014-05-s2000.parquet")
    ap.add_argument("--dev-n", type=int, default=300)
    ap.add_argument("--dmax", type=float, default=3000.0)
    ap.add_argument("--d", default="2,4,6,8,10")
    ap.add_argument("--dt", default="", help="levels in seconds, e.g. 30,60,120,300")
    ap.add_argument("--hist-pattern", default="", help="per-level history path with {v}")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", default="runs/tune")
    ap.add_argument("--only", default="", help="comma list of stage-2 methods to tune")
    ap.add_argument("--base-from", default="", help="best.json whose T-SP is reused (no stage 1)")
    ap.add_argument("--base-grid", choices=["default", "wide"], default="default")
    ap.add_argument("--ext-rt", action="store_true", help="FMM/ST-M grids x reverse_tolerance")
    a = ap.parse_args()
    out = Path(a.out)
    g = load_graph(a.graph)
    levels = parse_levels(a.d, a.dt)
    hist = load_histories(g, levels, a.hist, a.hist_pattern, a.dmax)
    trips = load_dev(a.dev, a.trips, "A", a.dev_n)

    all_grids = {**GRIDS, **EXT_GRIDS}
    sizes = {n: len(configs(n, g, {})) for n, g in [("T-SP", BASE_GRID), *all_grids.items()]}
    assert set(sizes.values()) == {BUDGET}, f"unequal tuning budget: {sizes}"
    only = [m for m in a.only.split(",") if m]
    unknown = set(only) - set(all_grids) - {"T-SP", "T-K", "L0", "L1"}  # T-SP: stage 1 only
    assert not unknown, f"unknown methods in --only: {unknown}"
    if only:
        grids = {n: all_grids[n] for n in only if n in all_grids}
    else:
        grids = {n: gr for n, gr in GRIDS.items() if n not in ON_REQUEST}
    if a.ext_rt:
        grids = ext_rt(grids)
    plain = [n for n in ("T-K", "L0", "L1") if not only or n in only]

    if a.base_from:
        src = json.loads(Path(a.base_from).read_text())
        tsp = config_from_dict(src["T-SP"])
        base = {"sigma": float(tsp.score.sigma), "beta": float(tsp.score.beta)}
        best = {"T-SP": tsp}
        report = {"T-SP": f"from {a.base_from}"}
        print("base from", a.base_from, base)
    else:
        grid1 = WIDE_BASE_GRID if a.base_grid == "wide" else BASE_GRID
        s1 = configs("T-SP", grid1, {})
        df1 = resume(out / "stage1", s1)
        if df1 is None:
            df1 = run_experiment(g, None, trips, s1, levels, out / "stage1", vars(a), a.workers)[0]
        best_tsp, table1 = best_of(df1, "T-SP")
        kv = (kv.split("=") for kv in best_tsp.split("|")[1].split(","))
        base = {k: float(v) for k, v in kv}
        print(table1.round(4).to_string())
        best = {"T-SP": replace(next(c for c in s1 if c.name == best_tsp), name="T-SP")}
        report = {"T-SP": table1.round(4).to_dict()}

    s2 = [*(c for n, gr in grids.items() for c in configs(n, gr, base))]
    for n in plain:  # no own parameters: shared base only
        c = preset(n, **base)
        c.name = n
        s2.append(c)
    if s2:
        df2 = resume(out / "stage2", s2)
        if df2 is None:
            df2 = run_experiment(g, hist, trips, s2, levels, out / "stage2", vars(a), a.workers)[0]
        for n in (*plain, *grids):
            bn, tab = best_of(df2, n)
            best[n] = replace(next(c for c in s2 if c.name == bn), name=n)
            report[n] = tab.round(4).to_dict()
            print(n, "->", bn, round(float(tab.iloc[0]), 4))
    (out / "best.json").write_text(json.dumps({k: asdict(v) for k, v in best.items()}, indent=2))
    (out / "tuning_table.json").write_text(json.dumps(report, indent=2))
    n_cfg = {n: sum(c.name.startswith(n + "|") for c in s2) for n in grids}
    print("configs tried per method:", n_cfg)


if __name__ == "__main__":
    main()
