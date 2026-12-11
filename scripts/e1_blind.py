"""E1 (dense history) scored against blind human labels (amendment 07).

Routes combined per city (all with --save-routes, same 300 trips as amendment 06):
  dense   FP-M, EFM-OLD, HTMM, L1 with the fixed E1 dense history  -> methods renamed "<m>:D"
  sparse  T-SP, L1, FP-M, HTMM (amend06/main), ST-M (amend06/stm), EFM-OLD (new co-thinned run)

Gates, in order; any failure stops before anything is scored against the labels:
  repro   len_f of every new / reused row == stored run (<= 1e-9): dense FP-M, EFM-OLD vs
          e1/test-fp, HTMM vs e1/test-htmm, L1 vs e1/test-l1sub on the l1sub2000 trips only;
          sparse EFM-OLD and amend06 routes vs confirm/{tn12,stm,htmm}.
  labels  the labels are those of amendment 06: per-trip reference scores and the human-label
          F of the amend06 rows equal amend06/score/main-{ref,trip}-scores exactly.

Quantities (paired trip bootstrap, 10,000, seed 0; B_AB = by reference - by human label):
  (a) history gain G_m = F(m:D) - F(m) for m in FP-M, EFM-OLD, HTMM, L1;
  (b) contrasts under the dense history; (d) G_FP-M - G_m for m in L1, HTMM, EFM-OLD;
  (c) rankings of six methods under the dense and under the co-thinned history; gain order.

    uv run python scripts/e1_blind.py score --labels data/porto/blind-labels \
        --ids data/porto/blind300.csv --graph data/porto/porto_drive.pkl \
        --dense runs/h1v2-porto/amend07/dense/trips.parquet \
        --efm-sparse runs/h1v2-porto/amend07/efm-sparse/trips.parquet \
        --a06 runs/h1v2-porto/amend06 --e1 runs/h1v2-porto/e1 \
        --confirm runs/h1v2-porto/confirm --l1-ids data/porto/e1-sub2000.csv \
        --out runs/h1v2-porto/amend07/score/e1
"""

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_spec = importlib.util.spec_from_file_location("e2_blind", Path(__file__).parent / "e2_blind.py")
e2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e2)

HIST = ["FP-M", "EFM-OLD", "HTMM", "L1"]
SUF = ":D"
LEVELS = e2.LEVELS
SPARSE6 = ["T-SP", "ST-M", "L1", "FP-M", "EFM-OLD", "HTMM"]
DENSE6 = ["T-SP", "ST-M", "L1:D", "FP-M:D", "EFM-OLD:D", "HTMM:D"]
ALL = SPARSE6 + [m + SUF for m in HIST]
NAME = dict(e2.NAME) | {"EFM-OLD": "EFM-OLD"}
NAME |= {m + SUF: NAME[m] + "·D" for m in HIST}
e2.NAME.update(NAME)  # contrast_tables formats rankings with e2.NAME
EXACT = 1e-12


def gain(m: str) -> dict[str, int]:
    return {m + SUF: 1, m: -1}


def minus(a: dict, b: dict) -> dict[str, int]:
    out = dict(a)
    for k, v in b.items():
        out[k] = out.get(k, 0) - v
    return {k: v for k, v in out.items() if v}


# name -> linear combination of method F (coefficients), as prespecified in amendment 07 §4
CONTRASTS: dict[str, tuple[str, dict[str, int]]] = {}
for _m in HIST:
    CONTRASTS[f"G {_m}"] = ("a", gain(_m))
for _a, _b in [
    ("L1:D", "T-SP"),
    ("L1:D", "FP-M:D"),
    ("FP-M:D", "T-SP"),
    ("L1:D", "HTMM:D"),
    ("HTMM:D", "T-SP"),
    ("EFM-OLD:D", "T-SP"),
    ("L1:D", "EFM-OLD:D"),
]:
    CONTRASTS[f"{_a} - {_b}"] = ("b", {_a: 1, _b: -1})
for _m in ["L1", "HTMM", "EFM-OLD"]:
    CONTRASTS[f"G FP-M - G {_m}"] = ("d", minus(gain("FP-M"), gain(_m)))


def lincon(w: pd.DataFrame, coefs: dict[str, int]) -> np.ndarray:
    """Per-trip value of sum(coef * F[method]) on a trip x method frame."""
    return sum(c * w[m] for m, c in coefs.items()).to_numpy()


def views(sc: pd.DataFrame, src: str) -> dict[str, pd.DataFrame]:
    """cell -> trip x method frame of F (src = ref | hum), plus 'mean' over the six levels."""
    w = sc.pivot_table(index=["trip_id", "cell"], columns="method", values=f"f_{src}")
    out = {"mean": w.groupby(level=0).mean()}
    for c in LEVELS:
        out[c] = w.xs(c, level=1)
    return out


def contrast_rows(sc: pd.DataFrame) -> list[dict]:
    v = {s: views(sc, s) for s in ("ref", "hum")}
    rows = []
    for cell in ["mean", *LEVELS]:
        for name, (part, coefs) in CONTRASTS.items():
            d_ref = lincon(v["ref"][cell], coefs)
            d_hum = lincon(v["hum"][cell], coefs)
            r = dict(cell=cell, part=part, contrast=name, n=len(d_ref))
            for k, d in (("ref", d_ref), ("hum", d_hum), ("bab", d_ref - d_hum)):
                r[k], r[f"{k}_lo"], r[f"{k}_hi"] = e2.boot(d)
            rows.append(r)
    return rows


def mean_rows(sc: pd.DataFrame) -> list[dict]:
    v = {s: views(sc, s) for s in ("ref", "hum")}
    return [
        dict(
            cell=c,
            method=m,
            n=len(v["ref"][c]),
            f_ref=v["ref"][c][m].mean(),
            f_hum=v["hum"][c][m].mean(),
        )
        for c in ["mean", *LEVELS]
        for m in ALL
    ]


def gain_order(con: pd.DataFrame) -> list[dict]:
    """Order of the four history gains (mean over levels and per level), by each source."""
    rows = []
    g = con[con.part == "a"]
    for cell, x in g.groupby("cell", sort=False):
        r = dict(cell=cell)
        for s in ("ref", "hum"):
            o = x.sort_values(s, ascending=False)
            r[f"order_{s}"] = " > ".join(c.removeprefix("G ") for c in o.contrast)
        r["same"] = r["order_ref"] == r["order_hum"]
        rows.append(r)
    return rows


def label_check(
    refs: pd.DataFrame, sc: pd.DataFrame, refs06: pd.DataFrame, sc06: pd.DataFrame
) -> dict:
    """Reference scores and human-label F of the amendment 06 rows must be unchanged."""
    a = refs.merge(refs06, on="trip_id", how="outer", suffixes=("", "_06"), indicator=True)
    ref_diff = max(float((a[k] - a[f"{k}_06"]).abs().max()) for k in ("p", "r", "f"))
    key = ["method", "level", "trip_id"]
    b = sc[sc.method.isin(e2.METHODS)][key + ["f_hum"]].merge(
        sc06[key + ["f_hum"]], on=key, how="outer", suffixes=("", "_06"), indicator=True
    )
    hum_diff = float((b.f_hum - b.f_hum_06).abs().max())
    r = dict(
        ref_trips=len(a),
        ref_unmatched=int((a._merge != "both").sum()),
        ref_max_abs_diff=ref_diff,
        hum_rows=len(b),
        hum_unmatched=int((b._merge != "both").sum()),
        hum_max_abs_diff=hum_diff,
    )
    r["passed"] = bool(
        r["ref_unmatched"] == 0
        and r["hum_unmatched"] == 0
        and ref_diff <= EXACT
        and hum_diff <= EXACT
    )
    return r


def read_runs(paths: list[str], cols: list[str], trips: set[int]) -> pd.DataFrame:
    df = pd.concat([pd.read_parquet(p, columns=cols) for p in paths], ignore_index=True)
    return df[df.trip_id.isin(trips)].reset_index(drop=True)


def cmd_score(a) -> None:
    from hmm_hist.realdata import load_graph

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ids = pd.read_csv(a.ids)
    use = ids[ids.status == "done"]
    trips = set(int(t) for t in use.trip_id)
    labs = e2.read_labels(Path(a.labels), a.labeler)
    labels = {t: e2.known_edges(labs[t]["route"]) for t in trips}
    cols = ["method", "level", "trip_id", "len_f", "ord_f", "route_pred", "route_ref"]
    okey = ["method", "level", "trip_id", "len_f"]
    a06, e1, cf = Path(a.a06), Path(a.e1), Path(a.confirm)

    dense = read_runs([a.dense], cols, trips)
    efm = read_runs([a.efm_sparse], cols, trips)
    reuse = read_runs(
        [str(a06 / "main/trips.parquet"), str(a06 / "stm/trips.parquet")], cols, trips
    )
    old_e1 = read_runs(
        [str(e1 / f"{r}/trips.parquet") for r in ("test-fp", "test-htmm", "test-l1sub")],
        okey,
        trips,
    )
    old_cf = read_runs(
        [str(cf / f"{r}/trips.parquet") for r in ("tn12", "stm", "htmm")], okey, trips
    )
    l1_ids = set(pd.read_csv(a.l1_ids).trip_id)
    repro = {
        "dense": e2.repro_check(dense, old_e1, {"L1": l1_ids}),
        "efm_sparse": e2.repro_check(efm, old_cf),
        "amend06": e2.repro_check(reuse, old_cf),
    }
    repro["dense"]["l1_checked_trips"] = len(trips & l1_ids)
    repro["dense"]["methods"] = sorted(dense.method.unique())
    repro["efm_sparse"]["methods"] = sorted(efm.method.unique())
    repro["passed"] = all(v["passed"] for v in repro.values() if isinstance(v, dict))
    (out.parent / f"{out.name}-repro.json").write_text(json.dumps(repro, indent=1))
    print("repro", json.dumps(repro))
    if not repro["passed"]:
        sys.exit("STOP: reproduction check failed; nothing scored against the labels")
    if sorted(dense.method.unique()) != sorted(HIST) or list(efm.method.unique()) != ["EFM-OLD"]:
        sys.exit("STOP: unexpected methods in the new runs")

    dense["method"] = dense.method + SUF
    runs = pd.concat([reuse, efm, dense], ignore_index=True)
    g = load_graph(a.graph)
    sc, refs = e2.score_rows(g, runs, labels)  # also checks route_ref is one per trip
    lc = label_check(
        refs,
        sc,
        pd.read_parquet(a06 / "score/main-ref-scores.parquet"),
        pd.read_parquet(a06 / "score/main-trip-scores.parquet"),
    )
    (out.parent / f"{out.name}-labelcheck.json").write_text(json.dumps(lc, indent=1))
    print("labels", json.dumps(lc))
    if not lc["passed"]:
        sys.exit("STOP: labels differ from amendment 06; nothing reported")
    sc.to_parquet(out.parent / f"{out.name}-trip-scores.parquet")  # trip level: stays here
    refs.to_parquet(out.parent / f"{out.name}-ref-scores.parquet")
    sc["cell"] = sc.level

    flags = use.set_index("trip_id")[["has_u", "has_k"]]
    subsets = {"all": sorted(trips), "complete": sorted(flags.index[~flags.has_u & ~flags.has_k])}
    means, con, ranks, info_n = [], [], [], {}
    for sub, tids in subsets.items():
        part = sc[sc.trip_id.isin(tids)]
        full = e2.complete_trips(part, LEVELS, ALL)
        info_n[sub] = dict(trips=len(tids), complete_cells=len(full), dropped=len(tids) - len(full))
        part = part[part.trip_id.isin(full)]
        means += [dict(subset=sub) | r for r in mean_rows(part)]
        con += [dict(subset=sub) | r for r in contrast_rows(part)]
        for hist, methods in (("dense", DENSE6), ("sparse", SPARSE6)):
            rr = e2.contrast_tables(part, LEVELS, [], methods)[2]
            ranks += [dict(subset=sub, history=hist) | r for r in rr]
    means, con, ranks = pd.DataFrame(means), pd.DataFrame(con), pd.DataFrame(ranks)
    gord = pd.DataFrame(
        [dict(subset=s) | r for s, x in con.groupby("subset", sort=False) for r in gain_order(x)]
    )
    refsum = pd.DataFrame(
        [dict(subset=s) | e2.ref_summary(refs[refs.trip_id.isin(t)]) for s, t in subsets.items()]
    )
    for df, name in (
        (means, "means"),
        (con, "contrasts"),
        (ranks, "ranks"),
        (gord, "gain-order"),
        (refsum, "ref-vs-human"),
    ):
        df.to_csv(out.parent / f"{out.name}-{name}.csv", index=False)
    info = dict(
        ids=f"{a.ids} sha256 {hashlib.sha256(Path(a.ids).read_bytes()).hexdigest()[:16]}",
        labels_used=len(labels),
        trips_with_u=int(use.has_u.sum()),
        trips_with_k=int(use.has_k.sum()),
        subsets=json.dumps(info_n),
        repro=json.dumps(repro),
        label_check=json.dumps(lc),
    )
    (out.parent / f"{out.name}-info.json").write_text(json.dumps(info, indent=1, default=str))
    con_v = con.copy()
    for k in ("ref", "hum", "bab"):
        con_v[k] = [
            e2.fmt_ci(x, lo, hi)
            for x, lo, hi in zip(con[k], con[f"{k}_lo"], con[f"{k}_hi"], strict=True)
        ]
    con_v = con_v[["subset", "part", "cell", "contrast", "n", "ref", "hum", "bab"]]
    e2.write_md(
        out.parent / f"{out.name}-summary.md",
        "E1 dense history, blind labels (amendment 07)",
        info,
        [
            ("Reference vs human label", refsum),
            ("Mean F (m:D = dense history)", means),
            ("Contrasts (a gain, b dense, d gain differences; * = CI excludes 0)", con_v),
            ("History gain order", gord),
            ("Rankings", ranks),
        ],
    )
    print(f"wrote {out.parent}/{out.name}-*")


def main() -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("score")
    p.add_argument("--labels", required=True)
    p.add_argument("--labeler", default="author1")
    p.add_argument("--ids", required=True)
    p.add_argument("--graph", required=True)
    p.add_argument("--dense", required=True, help="trips.parquet of the dense-history run")
    p.add_argument("--efm-sparse", required=True, help="trips.parquet of co-thinned EFM-OLD")
    p.add_argument("--a06", required=True, help="runs/h1v2-<city>/amend06")
    p.add_argument("--e1", required=True, help="runs/h1v2-<city>/e1 (stored E1 output)")
    p.add_argument("--confirm", required=True, help="runs/h1v2-<city>/confirm")
    p.add_argument("--l1-ids", required=True, help="trips of the stored dense L1 run")
    p.add_argument("--out", required=True, help="output prefix")
    a = ap.parse_args()
    {"score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
