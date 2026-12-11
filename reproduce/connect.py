"""Porto rows of tab:connect and the sensitivity of the main comparison to disconnected predictions.

tab:connect, on resolvable trips (scored for HMM-Shortest and HMM-Select at all six intervals):
- Retained: median (mean) number of observations kept by thinning (n_points), with the share of
  trips reduced to their two endpoints in brackets;
- other rows: share (%) of trips whose prediction has more than one connected segment
  (n_segments > 1). The HMM variants share one rate (reported from HMM-Select).

Sensitivity (Sect. 5.1 text), three scorings of the same main runs:
- base: as reported (disconnected predictions scored on their returned edges);
- conn: only trip x interval cells where every compared method (T-SP, L1, L2, L3, ST-M, FP-M,
  HTMM, and FMM at its intervals) returned one connected segment; six-interval means only on trips
  connected for all of them at all six intervals;
- zero: disconnected predictions get F = 0.
Paired trip bootstrap, 10,000 resamples in chunks of 1,000, seed 0.

Writes reproduce/out/tab_connect.csv, connect_sensitivity.csv, connect_best.csv, connect_cells.csv;
checks against reproduce/expected/connect.csv. Exit code 1 on mismatch.

    uv run python reproduce/connect.py
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from common import LEVELS, cohort, out
from main_tables import check, main_run, resolvable

LV = {f"dt={float(v)}": v for v in LEVELS}
ROWS = [("HMM variants", "L1"), ("FP-Matching", "FP-M"), ("ST-M", "ST-M"), ("FMM", "FMM"), ("EFM", "EFM-OLD"),
        ("GREEDY-SP", "GREEDY-SP")]
MASK = ["T-SP", "L1", "L2", "L3", "ST-M", "FP-M", "HTMM", "FMM"]
BEST = ["T-SP", "L1", "L2", "L2tau", "L3", "Lalt", "ST-M", "FMM", "FP-M", "HTMM", "EFM-OLD", "GREEDY-SP"]
PAIRS6 = [(m, "T-SP") for m in ["L1", "ST-M", "FP-M", "HTMM", "EFM-OLD"]] + [("L1", "ST-M"), ("L1", "FP-M")]
PAIRSL = [("L1", "T-SP"), ("L1", "FP-M"), ("L1", "ST-M"), ("HTMM", "T-SP"), ("L1", "FMM")]


def boot(d: np.ndarray, n: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    m = np.empty(n)
    for k in range(0, n, 1000):  # chunks to bound memory
        m[k:k + 1000] = d[rng.integers(0, len(d), (1000, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def connect_table(run: pd.DataFrame, got: dict) -> pd.DataFrame:
    rows = []
    for v in ("all", "ge5"):
        sub = run[run.trip_id.isin(set(cohort(v).trip_id))]
        trips = resolvable(sub).index
        sub = sub[sub.trip_id.isin(trips)]
        tsp = sub[sub.method == "T-SP"]
        r = dict(cohort=v, quantity="Retained")
        for lvl, s in tsp.groupby("level"):
            x = s.n_points
            lv = LV[lvl]
            got[f"{v}|{lv}|retained|median"], got[f"{v}|{lv}|retained|mean"] = x.median(), x.mean()
            got[f"{v}|{lv}|retained|two"] = 100 * (x == 2).mean()
            r[f"{lv} s"] = f"{x.median():.0f} ({x.mean():.1f}) [{100 * (x == 2).mean():.1f}]"
        rows.append(r)
        for name, m in ROWS:
            s = sub[sub.method == m]
            r = dict(cohort=v, quantity=name)
            for lv in LEVELS:
                t = s[s.level == f"dt={float(lv)}"]
                if t.empty:
                    r[f"{lv} s"] = "NE"
                    continue
                p = 100 * (t.n_segments > 1).mean()
                got[f"{v}|{lv}|disconnected|{m}"] = p
                r[f"{lv} s"] = f"{p:.2f}"
            rows.append(r)
        hmm = [m for m in ("T-SP", "L0", "L1", "L2", "L2tau", "L3", "Lalt", "T-K") if m in set(sub.method)]
        w = sub[sub.method.isin(hmm)].assign(b=lambda x: x.n_segments > 1).pivot_table(
            index=["trip_id", "level"], columns="method", values="b")
        same = bool((w.nunique(axis=1) == 1).all())
        got[f"{v}|hmm_share_one_rate"] = float(same)
        got[f"{v}|any_empty"] = float((sub.failed.astype(bool)).sum()) if "failed" in sub else 0.0
    return pd.DataFrame(rows)


def sensitivity(run: pd.DataFrame, got: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows, best_rows, info = [], [], []
    for v in ("all", "ge5"):
        sub = run[run.trip_id.isin(set(cohort(v).trip_id))]
        F = sub.pivot_table(index=["trip_id", "level"], columns="method", values="f")
        S = sub.pivot_table(index=["trip_id", "level"], columns="method", values="n_segments")
        ok = F[["T-SP", "L1"]].notna().all(axis=1).groupby(level=0).sum()
        trips = ok.index[ok == 6]
        F, S = F.loc[trips], S.loc[trips]
        cols = [m for m in MASK if m in S]
        allconn = ((S[cols] == 1) | S[cols].isna()).all(axis=1)
        trip_allconn = allconn.groupby(level=0).all()
        info.append(dict(cohort=v, trips=len(trips), cells=len(F), cells_conn=int(allconn.sum()),
                         trips_conn6=int(trip_allconn.sum())))
        got[f"{v}|conn|cell_share"] = 100 * allconn.mean()
        variants = {"base": F, "conn": F[allconn], "zero": F.where(~(S > 1), 0.0)}
        for name, G in variants.items():
            if name == "conn":
                keep = trip_allconn[trip_allconn].index
                per = G[G.index.get_level_values(0).isin(keep)].groupby(level=0).mean()
            else:
                per = G.groupby(level=0).mean()
            for a, b in PAIRS6:
                d = (per[a] - per[b]).dropna().to_numpy()
                est, lo, hi = boot(d)
                rows.append(dict(cohort=v, variant=name, level="6", contrast=f"{a}-{b}", n=len(d), est=est, lo=lo, hi=hi))
                got[f"{v}|{name}|6|{a}-{b}|est"] = est
            for lv in LEVELS:
                g = G.xs(f"dt={float(lv)}", level=1)
                means = g.mean()
                bm = means[[m for m in BEST if m in means and not np.isnan(means[m])]].sort_values(ascending=False)
                best_rows.append(dict(cohort=v, variant=name, level=lv, n=len(g), first=bm.index[0],
                                      second=bm.index[1], gap=bm.iloc[0] - bm.iloc[1]))
                for a, b in PAIRSL:
                    if a in g and b in g:
                        d = (g[a] - g[b]).dropna().to_numpy()
                        if len(d):
                            est, lo, hi = boot(d)
                            rows.append(dict(cohort=v, variant=name, level=str(lv), contrast=f"{a}-{b}", n=len(d),
                                             est=est, lo=lo, hi=hi))
                            got[f"{v}|{name}|{lv}|{a}-{b}|est"] = est
        print(f"{v}: {info[-1]}", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(best_rows), pd.DataFrame(info)


def claims(got: dict, best: pd.DataFrame) -> int:
    bad = 0

    def say(ok: bool, text: str) -> None:
        nonlocal bad
        bad += not ok
        print(f"{'ok  ' if ok else 'DIFF'} {text}")

    for v in ("all", "ge5"):
        say(got[f"{v}|hmm_share_one_rate"] == 1.0, f"HMM variants share one disconnection rate ({v})")
        say(got[f"{v}|any_empty"] == 0.0, f"no method returned an empty route ({v})")
        ch = abs(got[f"{v}|zero|6|L1-T-SP|est"] - got[f"{v}|base|6|L1-T-SP|est"])
        say(round(ch, 3) <= 0.001, f"zero scoring moves HMM-Select minus HMM-Shortest by at most 0.001 ({v}): {ch:.4f}")
        share = got[f"{v}|conn|cell_share"]
        say(88 <= round(share) <= 97, f"connected cells are 88% to 97% of cells ({v}): {share:.1f}%")
    b = best[(best.cohort == "all")].set_index(["variant", "level"])["first"]
    zero = [b[("zero", lv)] for lv in LEVELS]
    say(zero == ["ST-M"] * 3 + ["FP-M"] * 3, f"zero scoring, all: ST-M best 30-120 s, FP-Matching from 180 s: {zero}")
    for v in ("all", "ge5"):
        c30 = best[(best.cohort == v) & (best.variant == "conn") & (best.level == 30)]["first"].iloc[0]
        say(c30 != "ST-M", f"connected cells remove the 30 s lead of ST-M ({v}): best {c30}")
    a, z = got["all|conn|180|L1-FP-M|est"], got["all|conn|240|L1-FP-M|est"]
    say(a > 0 > z, f"connected cells: HMM-Select minus FP-Matching changes sign between 180 and 240 s ({a:+.4f}, {z:+.4f})")
    g30 = got.get("all|30|disconnected|GREEDY-SP", float("nan"))
    say(round(g30) <= 52, f"EFM and GREEDY-SP disconnected at 30 s up to 52%: EFM {got['all|30|disconnected|EFM-OLD']:.1f}, GREEDY-SP {g30:.1f}")
    return bad


def main() -> None:
    run = main_run()
    got: dict[str, float] = {}
    connect_table(run, got).to_csv(out("tab_connect.csv"), index=False)
    rows, best, info = sensitivity(run, got)
    rows.to_csv(out("connect_sensitivity.csv"), index=False)
    best.to_csv(out("connect_best.csv"), index=False)
    info.to_csv(out("connect_cells.csv"), index=False)
    bad = check(got, "connect.csv") + claims(got, best)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
