"""Porto numbers of Sect. 5.5 (Mechanisms and Errors) and of Threats ("Pipeline differences")
that follow from the stored gap diagnostics (gaps.parquet of the main runs).

One gaps.parquet row is a pair of consecutive retained observations (a gap) of one trip, method
and interval. Columns used: stratum ("same" when both reference edges coincide), n_conn (distinct
connectors for the reference candidate pair), conn_src (sources of the decoded connector: "sp"
shortest path, "hist" historical, "efm" frequency chain; empty when the gap was not connected),
conn_hit (the exact reference connector is in the method's connector set), correct (the decoded
connector equals the reference connector), cand_a/cand_b (reference edges are candidates).

Connector diagnostics: Porto all cohort, gaps whose endpoints lie on different reference edges.
Error breakdown: trips of the all cohort scored for all nine reported methods at all six
intervals; "lost by scoring" = reference connector available but not decoded, "missing
connector" = reference connector not in the connector set (FP-Matching and HTMM decode from their
own sets, so their split is approximate).

Not recomputed here (they need the road graph, the dense-GPS references or the history index,
rebuilt by the full pipeline): route-feature tertiles (route length, parallel roads, intersection
density) and the support saturation numbers (share of gaps with support, median N, N/(N+alpha)).
The HMM-Support minus HMM-Fixed range is part of the main tables.

    uv run python reproduce/mechanisms.py

Writes reproduce/out/mechanisms-{connectors,gaps,trips,values}.csv and exits 1 if a number differs
from the paper (reproduce/expected/mechanisms.csv).
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from common import LEVELS, RUNS, cohort, load_runs, out
from e1_e2 import check

LV = [f"dt={float(v)}" for v in LEVELS]
SCORED_METHODS = ["T-SP", "ST-M", "GREEDY-SP", "L1", "L2", "L3", "FP-M", "EFM-OLD", "HTMM"]
E4_METHODS = ["T-SP", "L1", "FP-M", "HTMM", "ST-M"]


def gaps(methods_by_run: dict, ids: set) -> pd.DataFrame:
    cols = [
        "method",
        "level",
        "trip_id",
        "stratum",
        "n_conn",
        "conn_src",
        "conn_hit",
        "correct",
        "cand_a",
        "cand_b",
    ]
    parts = []
    for run, ms in methods_by_run.items():
        t = pq.read_table(
            RUNS / "confirm" / run / "gaps.parquet", columns=cols, filters=[("method", "in", ms)]
        ).to_pandas()
        t["trip_id"] = t.trip_id.astype(str)
        parts.append(t[t.trip_id.isin(ids) & t.level.isin(LV)])
    g = pd.concat(parts, ignore_index=True)
    g["conn_src"] = g.conn_src.fillna("")
    g["unconnected"] = g.conn_src == ""
    g["non_shortest"] = ~g.conn_src.str.contains("sp") & ~g.unconnected
    return g


def connectors(got: dict) -> pd.DataFrame:
    ids = set(cohort("all").trip_id)
    g = gaps({"tn12": ["T-SP", "L0", "L1"]}, ids)
    d = g[g.stratum != "same"]
    rows = []
    for (m, lev), x in list(d.groupby(["method", "level"])) + [
        ((m, "6"), x) for m, x in d.groupby("method")
    ]:
        rows.append(
            dict(
                method=m,
                level=lev,
                gaps=len(x),
                two_plus_connectors=(x.n_conn >= 2).mean(),
                non_shortest_decoded=x.non_shortest.mean(),
                reference_admissible=x.conn_hit.mean(),
                decoded_is_reference=x.correct.mean(),
            )
        )
    t = pd.DataFrame(rows)
    a = t[t.level == "6"].set_index("method")
    got["mech.gaps_different_edges"] = a.at["T-SP", "gaps"]
    got["mech.l0.two_plus_connectors"] = 100 * a.at["L0", "two_plus_connectors"]
    got["mech.l0.non_shortest"] = 100 * a.at["L0", "non_shortest_decoded"]
    got["mech.tsp.non_shortest"] = 100 * a.at["T-SP", "non_shortest_decoded"]
    got["mech.l1.non_shortest"] = 100 * a.at["L1", "non_shortest_decoded"]
    got["mech.l1.non_shortest_300"] = (
        100 * t.set_index(["method", "level"]).at[("L1", "dt=300.0"), "non_shortest_decoded"]
    )
    got["mech.tsp.admissible"] = 100 * a.at["T-SP", "reference_admissible"]
    got["mech.l0.admissible"] = 100 * a.at["L0", "reference_admissible"]
    got["mech.tsp.decoded_is_reference"] = 100 * a.at["T-SP", "decoded_is_reference"]
    got["mech.l0.decoded_is_reference"] = 100 * a.at["L0", "decoded_is_reference"]
    return t


def errors(got: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    man = cohort("all")
    run = load_runs(["confirm/tn12", "confirm/stm", "confirm/htmm"])
    run = run[run.trip_id.isin(set(man.trip_id)) & run.level.isin(LV)]
    w = run[run.method.isin(SCORED_METHODS)].pivot_table(
        index="trip_id", columns=["method", "level"], values="f"
    )
    w = w.reindex(columns=pd.MultiIndex.from_product([SCORED_METHODS, LV])).dropna()
    ids = set(w.index)
    got["mech.e4.trips"] = len(ids)

    r = run[run.trip_id.isin(ids) & run.method.isin(E4_METHODS)].copy()
    r["ratio"] = np.where(r.len_p > 0, r.len_r / r.len_p, np.nan)  # predicted / reference length
    trips = (
        r.groupby(["method", "level"])
        .agg(
            n=("trip_id", "size"),
            precision=("len_p", "mean"),
            recall=("len_r", "mean"),
            share_longer_20pct=("ratio", lambda s: (s > 1.2).mean()),
        )
        .reset_index()
    )

    g = gaps({"tn12": ["T-SP", "L1", "FP-M"], "stm": ["ST-M"], "htmm": ["HTMM"]}, ids)
    both = g.cand_a.fillna(False).astype(bool) & g.cand_b.fillna(False).astype(bool)
    hit = g.conn_hit.fillna(False).astype(bool)
    wrong = ~g.correct.astype(bool)
    g["lost_missing"] = both & ~hit
    g["lost_scoring"] = both & hit & wrong & ~g.unconnected
    g["both"] = both
    rows = []
    for (m, lev), x in g.groupby(["method", "level"]):
        b = x[x.both]
        rows.append(
            dict(
                method=m,
                level=lev,
                gaps=len(x),
                unconnected=x.unconnected.mean(),
                wrong=(~x.correct.astype(bool)).mean(),
                missing_given_both=b.lost_missing.mean(),
                scoring_given_both=b.lost_scoring.mean(),
            )
        )
    gt = pd.DataFrame(rows)

    gi = gt.set_index(["method", "level"])
    ti = trips.set_index(["method", "level"])
    for m, k in (("T-SP", "tsp"), ("FP-M", "fp"), ("HTMM", "htmm")):
        got[f"mech.{k}.lost_scoring_30"] = 100 * gi.at[(m, "dt=30.0"), "scoring_given_both"]
    got["mech.htmm.longer20_30"] = 100 * ti.at[("HTMM", "dt=30.0"), "share_longer_20pct"]
    got["mech.tsp_l1.longer20_30.max"] = 100 * max(
        ti.at[(m, "dt=30.0"), "share_longer_20pct"] for m in ("T-SP", "L1")
    )
    got["mech.htmm.precision_30"] = ti.at[("HTMM", "dt=30.0"), "precision"]
    got["mech.tsp.precision_30"] = ti.at[("T-SP", "dt=30.0"), "precision"]
    miss300 = [gi.at[(m, "dt=300.0"), "missing_given_both"] for m in ("T-SP", "L1", "FP-M", "HTMM")]
    got["mech.missing_300.min"], got["mech.missing_300.max"] = (
        100 * min(miss300),
        100 * max(miss300),
    )
    got["mech.missing_300.within_39.5_49.0"] = float(
        0.395 <= min(miss300) and max(miss300) <= 0.4905
    )
    unc = gt[gt.method.isin(["T-SP", "L1", "FP-M", "HTMM"])].unconnected.max()
    got["mech.unconnected.max"] = 100 * unc
    got["mech.unconnected_le_1.3pct"] = float(unc <= 0.0135)
    return trips, gt


def main() -> None:
    np.seterr(all="ignore")
    got: dict = {}
    connectors(got).to_csv(out("mechanisms-connectors.csv"), index=False)
    trips, gt = errors(got)
    trips.to_csv(out("mechanisms-trips.csv"), index=False)
    gt.to_csv(out("mechanisms-gaps.csv"), index=False)
    pd.Series(got, name="value").rename_axis("key").to_csv(out("mechanisms-values.csv"))
    for k, v in got.items():
        print(f"{k}: {v:.6g}")
    sys.exit(1 if check("mechanisms", got) else 0)


if __name__ == "__main__":
    main()
