"""Order-aware metric F_o versus length F (Threats to Validity, "Implementation and metric").

A rerun of the main condition on 1,000 random trips (data/porto/order-sub1000.csv; runs
order/main and order/stm, stored as amend05/{main,stm}) stores both the length F and the order-aware
F_o (weighted longest common subsequence of edges). This script

- checks that the rerun reproduces the length F of the main runs for the same rows;
- reports the share of trip and interval cells with F_o < F, the change of method means and of
  paired contrasts when F_o replaces F, and the ranking of methods at every interval under both
  metrics (cohorts All and Long; paired trip bootstrap 10,000, seed 0).

    uv run python reproduce/order.py

Writes reproduce/out/order-{means,contrasts,ranking,values}.csv and exits 1 if a number differs from
the paper (reproduce/expected/order.csv).
"""

from __future__ import annotations

import sys
from itertools import combinations

import numpy as np
import pandas as pd
from common import LEVELS, RUNS, cohort, out
from e1_e2 import check, script

h1 = script("h1v2_report")
NAME = {
    "T-SP": "HMM-Shortest",
    "L1": "HMM-Select",
    "FP-M": "FP-Matching",
    "ST-M": "ST-M",
    "HTMM": "HTMM",
}
PAIRS = [
    ("L1", "T-SP"),
    ("L1", "FP-M"),
    ("L1", "ST-M"),
    ("FP-M", "T-SP"),
    ("HTMM", "T-SP"),
    ("ST-M", "T-SP"),
    ("L1", "HTMM"),
]


def lv(v) -> str:
    return f"dt={float(v)}"


def main() -> None:
    np.seterr(all="ignore")
    got: dict = {}
    cols = ["method", "level", "trip_id", "len_f", "ord_f"]
    new = pd.concat(
        [
            pd.read_parquet(RUNS / "amend05" / d / "trips.parquet", columns=cols)
            for d in ("main", "stm")
        ]
    )
    new["trip_id"] = new.trip_id.astype(str)
    old = pd.concat(
        [
            pd.read_parquet(RUNS / "confirm" / d / "trips.parquet", columns=cols[:4])
            for d in ("tn12", "stm", "htmm")
        ]
    )
    old["trip_id"] = old.trip_id.astype(str)
    m = new.merge(old, on=["method", "level", "trip_id"], how="left", suffixes=("", "_main"))
    got["order.repro.missing"] = int(m.len_f_main.isna().sum())
    got["order.repro.max_abs_diff"] = float((m.len_f - m.len_f_main).abs().max())
    got["order.n_trips"] = new.trip_id.nunique()

    ge5 = set(cohort("ge5").trip_id)
    means, rows, rank = [], [], []
    below, dmean, dcon, swaps, swap_gap = [], [], [], 0, 0.0
    for coh in ("all", "long"):
        sub = new[new.method.isin(NAME)]
        sub = sub if coh == "all" else sub[sub.trip_id.isin(ge5)]
        per = {}
        for metric in ("len_f", "ord_f"):
            w = sub.pivot_table(index=["trip_id", "level"], columns="method", values=metric)
            cnt = w.notna().all(axis=1).groupby(level=0).sum()
            w = w.loc[cnt.index[cnt == len(LEVELS)]]
            per[metric] = {"6": w.groupby(level=0).mean()}
            per[metric].update({str(v): w.xs(lv(v), level=1) for v in LEVELS})
        c = sub.dropna(subset=["len_f", "ord_f"])
        below.append(float((c.ord_f < c.len_f - 1e-12).mean()))
        for level, pf in per["len_f"].items():
            po = per["ord_f"][level]
            for mth in NAME:
                means.append(
                    dict(
                        cohort=coh,
                        level=level,
                        method=mth,
                        n=len(pf),
                        F=pf[mth].mean(),
                        F_o=po[mth].mean(),
                    )
                )
                dmean.append(abs(po[mth].mean() - pf[mth].mean()))
            for a, b in PAIRS:
                for metric, p in (("F", pf), ("F_o", po)):
                    est, lo, hi = h1.boot_mean((p[a] - p[b]).to_numpy())
                    rows.append(
                        dict(
                            cohort=coh,
                            level=level,
                            metric=metric,
                            contrast=f"{a} - {b}",
                            n=len(p),
                            est=est,
                            lo=lo,
                            hi=hi,
                        )
                    )
                dcon.append(abs((po[a] - po[b]).mean() - (pf[a] - pf[b]).mean()))
            if level == "6":
                continue
            of, oo = pf.mean().sort_values(ascending=False), po.mean().sort_values(ascending=False)
            rank.append(
                dict(
                    cohort=coh,
                    level=level,
                    F=" > ".join(NAME[x] for x in of.index),
                    F_o=" > ".join(NAME[x] for x in oo.index),
                )
            )
            for x, y in combinations(NAME, 2):
                if (of[x] - of[y]) * (oo[x] - oo[y]) < 0:
                    swaps += 1
                    swap_gap = max(swap_gap, abs(of[x] - of[y]), abs(oo[x] - oo[y]))
    got["order.below.min"], got["order.below.max"] = min(below), max(below)
    got["order.max_mean_change"] = max(dmean)
    got["order.max_contrast_change"] = max(dcon)
    got["order.swaps"] = swaps
    got["order.swap_gap_lt_0.001"] = float(swap_gap < 0.001)
    # paper: "1% to 3% of cells", "at most 0.0011", "at most 0.0007", "one swap" (both datasets)
    got["order.below_within_1_3pct"] = float(0.005 <= min(below) and max(below) < 0.035)
    got["order.mean_change_le_0.0011"] = float(max(dmean) <= 0.00115)
    got["order.contrast_change_le_0.0007"] = float(max(dcon) <= 0.00075)
    got["order.swaps_le_1"] = float(swaps <= 1)

    pd.DataFrame(means).to_csv(out("order-means.csv"), index=False)
    pd.DataFrame(rows).to_csv(out("order-contrasts.csv"), index=False)
    pd.DataFrame(rank).to_csv(out("order-ranking.csv"), index=False)
    pd.Series(got, name="value").rename_axis("key").to_csv(out("order-values.csv"))
    for k, v in got.items():
        print(f"{k}: {v:.6g}")
    sys.exit(1 if check("order", got) else 0)


if __name__ == "__main__":
    main()
