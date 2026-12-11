"""Porto numbers of E1 (fixed dense history, Table tab:e1 and Sect. 5.3) and E2 (equal density
masks, Table tab:e5 and Sect. 5.4).

E1: methods matched with the fixed dense history carry the suffix "·D" (runs e1/test-fp,
e1/test-htmm, e1/test-l1sub); the main-condition runs (main/tn12, stm, htmm) keep their names.
Per-trip F is averaged over the six intervals on the scorable trips of the cohort (T-SP present),
as in scripts/h1v2_report.py; paired trip bootstrap, 10,000 resamples, seed 0. HMM-Select with
dense history ran on a random subsample of 2,000 trips (data/porto/e1-sub2000.csv); its row of
the table compares on that subsample.

E2: runs e5/test-fast (T-SP, FP-M, EFM), e5/test-l1sub (HMM-Select, 500 trips), e5/test-htmm and
e5/test-stm on the masks of data/h1v2/porto-e5-masks.parquet. Per trip, pattern, interval and
method, F is the mean over the three replicates. The table uses the 500 trips on which
HMM-Select ran; block - uniform is paired by trip.

    uv run python reproduce/e1_e2.py

Writes reproduce/out/e1.csv, reproduce/out/e2.csv, reproduce/out/e1_e2-check.csv and exits 1 if a number
differs from the value printed in the paper (reproduce/expected/e1_e2.csv).
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from common import DATA, LEVELS, ROOT, cohort, load_runs, out, script

h1 = script("h1v2_report")
D = "·D"
E1_METHODS = ["L1", "FP-M", "EFM-OLD", "HTMM"]


def lv(v) -> str:
    return f"dt={float(v)}"


def check(name: str, got: dict) -> int:
    """Compare computed values with reproduce/expected/<name>.csv at the printed precision."""
    exp = pd.read_csv(ROOT / "reproduce" / "expected" / f"{name}.csv")
    rows, bad = [], 0
    for r in exp.itertuples():
        v = got.get(r.key)
        ok = v is not None and abs(v - r.value) <= 0.5 * 10.0 ** (-r.decimals) + 1e-12
        bad += not ok
        rows.append(dict(key=r.key, paper=r.value, computed=v, decimals=r.decimals, match=ok))
    pd.DataFrame(rows).to_csv(out(f"{name}-check.csv"), index=False)
    for r in rows:
        if not r["match"]:
            print(f"MISMATCH {r['key']}: paper {r['paper']} computed {r['computed']}")
    print(f"{name}: {len(rows) - bad}/{len(rows)} numbers match the paper")
    return bad


def e1(got: dict) -> pd.DataFrame:
    co = load_runs(["confirm/tn12", "confirm/stm", "confirm/htmm"])
    co = co[co.method.isin(["T-SP", "L1", "FP-M", "EFM-OLD", "ST-M", "HTMM"])]
    de = load_runs(["e1/test-fp", "e1/test-htmm", "e1/test-l1sub"], D)
    run = pd.concat([co, de], ignore_index=True)
    sub = run[run.trip_id.isin(set(cohort("all").trip_id))]
    p6 = h1.per_trip(sub).dropna(subset=["T-SP"])
    l1ids = pd.read_csv(DATA / "e1-sub2000.csv", dtype={"trip_id": str}).trip_id
    q6 = p6[p6.index.isin(set(l1ids))].dropna(subset=["L1" + D])
    pv = {v: h1.per_trip(sub, (v,)).loc[lambda x: x.index.isin(p6.index)] for v in LEVELS}
    qv = {v: x[x.index.isin(q6.index)] for v, x in pv.items()}

    rows = [dict(method="T-SP", n=len(p6), thinned=p6["T-SP"].mean())]
    got["e1.tsp.thinned"] = p6["T-SP"].mean()
    got["e1.l1sub.tsp"] = q6["T-SP"].mean()
    got["e1.l1sub.l1.thinned"] = q6["L1"].mean()
    got["e1.full.l1.thinned"] = p6["L1"].mean()
    for m in E1_METHODS:
        p, w = (q6, qv) if m == "L1" else (p6, pv)
        r = dict(method=m, n=len(p), thinned=p[m].mean(), dense=p[m + D].mean())
        (g,) = h1.contrast_rows(p, [(m + D, m)], "6")
        r.update(gain=g["est"], gain_lo=g["lo"], gain_hi=g["hi"])
        for v in LEVELS:
            r[f"gain_{v}"] = (w[v][m + D] - w[v][m]).mean()
        if m != "EFM-OLD":
            (t,) = h1.contrast_rows(p, [(m + D, "T-SP")], "6")
            r.update(dense_tsp=t["est"], dense_tsp_lo=t["lo"], dense_tsp_hi=t["hi"])
        rows.append(r)
        k = {"L1": "l1", "FP-M": "fp", "EFM-OLD": "efm", "HTMM": "htmm"}[m]
        for c in (
            "thinned",
            "dense",
            "gain",
            "gain_lo",
            "gain_hi",
            "gain_300",
            "dense_tsp",
            "dense_tsp_lo",
            "dense_tsp_hi",
        ):
            if c in r:
                got[f"e1.{k}.{c}"] = r[c]
    tab = pd.DataFrame(rows)

    # Sect. 5.3 text
    got["e1.max_gain_30"] = max(tab[f"gain_{30}"].dropna())
    for m, k in (("FP-M", "fp"), ("HTMM", "htmm")):  # gains on the HMM-Select subsample
        got[f"e1.l1sub.{k}.gain"] = (q6[m + D] - q6[m]).mean()
    got["e1.l1sub.l1_tsp.thinned"] = (q6["L1"] - q6["T-SP"]).mean()
    got["e1.l1sub.l1_tsp.dense"] = (q6["L1" + D] - q6["T-SP"]).mean()
    (c,) = h1.contrast_rows(q6, [("L1" + D, "FP-M" + D)], "6")
    got.update({"e1.l1d_fpd": c["est"], "e1.l1d_fpd_lo": c["lo"], "e1.l1d_fpd_hi": c["hi"]})
    # interval where FP-M·D overtakes L1·D, and order at 300 s (all on the HMM-Select subsample)
    diff = {v: (qv[v]["L1" + D] - qv[v]["FP-M" + D]).mean() for v in LEVELS}
    first_neg = next(v for v in LEVELS if diff[v] < 0)
    got["e1.crossover_dense_upper"] = first_neg
    o = (
        qv[300][["FP-M" + D, "HTMM" + D, "L1" + D, "ST-M", "T-SP"]]
        .mean()
        .sort_values(ascending=False)
    )
    got["e1.order300_is_fp_htmm_l1_stm_tsp"] = float(
        list(o.index) == ["FP-M" + D, "HTMM" + D, "L1" + D, "ST-M", "T-SP"]
    )
    got["e1.htmm_gt_l1_240"] = float(qv[240]["HTMM" + D].mean() > qv[240]["L1" + D].mean())
    for v in (30, 60):
        got[f"e1.htmmd_lt_tsp_{v}"] = float(pv[v]["HTMM" + D].mean() < pv[v]["T-SP"].mean())
    return tab


def e2(got: dict) -> pd.DataFrame:
    run = load_runs(["e5/test-fast", "e5/test-l1sub", "e5/test-htmm", "e5/test-stm"])
    mk = pd.read_parquet(ROOT / "data" / "h1v2" / "porto-e5-masks.parquet")
    mk["trip_id"] = mk["trip_id"].astype(str)
    mk = mk[mk.ok][["trip_id", "mask_id", "pattern", "dt", "rep", "max_gap"]]
    run = run.assign(mask_id=run.level.str.replace("mk=", "").astype(float).astype(int))
    run = run.merge(mk, on=["trip_id", "mask_id"])
    w = run.pivot_table(
        index=["trip_id", "pattern", "dt"], columns="method", values="f", aggfunc="mean"
    )
    w = w[w["L1"].notna()]
    got["e2.n_trips"] = w.index.get_level_values(0).nunique()
    rows = []
    keys = {"T-SP": "tsp", "ST-M": "stm", "L1": "l1", "FP-M": "fp", "HTMM": "htmm"}
    b3 = []
    for dt in sorted(w.index.get_level_values("dt").unique()):
        base = w.xs(("uniform", dt), level=("pattern", "dt"))
        for m, k in keys.items():
            r = dict(dt=int(dt), method=m, n=len(base), uniform=base[m].mean())
            for pat in ("block1", "block3", "random"):
                cur = w.xs((pat, dt), level=("pattern", "dt"))
                d = (cur[m] - base[m]).dropna().to_numpy()
                r[f"{pat}_minus_uniform"], r[f"{pat}_lo"], r[f"{pat}_hi"] = h1.boot_mean(d)
            rows.append(r)
            got[f"e2.{k}.uniform.{int(dt)}"] = r["uniform"]
            got[f"e2.{k}.block1.{int(dt)}"] = r["block1_minus_uniform"]
            b3.append(r["block3_minus_uniform"])
        if dt == 60:
            for pat in ("uniform", "block1"):
                cur = w.xs((pat, dt), level=("pattern", "dt"))
                (c,) = h1.contrast_rows(cur, [("L1", "FP-M")], pat)
                got.update(
                    {
                        f"e2.l1_fp.60.{pat}": c["est"],
                        f"e2.l1_fp.60.{pat}_lo": c["lo"],
                        f"e2.l1_fp.60.{pat}_hi": c["hi"],
                    }
                )
    tab = pd.DataFrame(rows)
    got["e2.block3.min_drop"] = -max(b3)
    got["e2.block3.max_drop"] = -min(b3)
    # longest gap under one block (Sect. 5.4: median 480 to 661 s over both datasets)
    gaps = mk[mk.pattern == "block1"].groupby("dt").max_gap.median()  # all 2,000 trips
    got["e2.block1.max_gap_median.min"] = gaps.min()
    # rankings: L1 first and FP-M/HTMM last under uniform 60 s; FP-M first under block1 everywhere
    u60 = tab[tab.dt == 60].set_index("method").uniform.sort_values(ascending=False)
    got["e2.uniform60.l1_first"] = float(u60.index[0] == "L1")
    got["e2.uniform60.fp_htmm_last"] = float(set(u60.index[-2:]) == {"FP-M", "HTMM"})
    tab["block1"] = tab.uniform + tab.block1_minus_uniform
    fp_first = all(t.set_index("method").block1.idxmax() == "FP-M" for _, t in tab.groupby("dt"))
    got["e2.block1.fp_first_all"] = float(fp_first)
    htmm_over_l1 = all(
        t.set_index("method").block1["HTMM"] > t.set_index("method").block1["L1"]
        for _, t in tab.groupby("dt")
    )
    got["e2.block1.htmm_over_l1_from60"] = float(htmm_over_l1)
    above = True
    for pat in ("uniform", "random", "block1", "block3"):
        for dt in sorted(w.index.get_level_values("dt").unique()):
            cur = w.xs((pat, dt), level=("pattern", "dt")).mean()
            above &= cur["L1"] > cur["T-SP"] and cur["L1"] > cur["ST-M"]
    got["e2.l1_above_tsp_stm_all_masks"] = float(above)
    return tab


def main() -> None:
    np.seterr(all="ignore")
    got: dict = {}
    t1 = e1(got)
    t1.to_csv(out("e1.csv"), index=False)
    t2 = e2(got)
    t2.to_csv(out("e2.csv"), index=False)
    pd.Series(got, name="value").rename_axis("key").to_csv(out("e1_e2-values.csv"))
    print(t1.round(4).to_string(index=False))
    print(
        t2[["dt", "method", "n", "uniform", "block1_minus_uniform", "block3_minus_uniform"]]
        .round(4)
        .to_string(index=False)
    )
    sys.exit(1 if check("e1_e2", got) else 0)


if __name__ == "__main__":
    main()
