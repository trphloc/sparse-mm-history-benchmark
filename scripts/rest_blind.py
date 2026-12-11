"""Remaining H1-v2 methods scored against blind human labels (amendment 07a).

Main condition (co-thinned history, six levels), same 300 trips and labels as amendment 06.
New runs: T-K, L0, L2, L2tau, L3, Lalt, GREEDY-SP, EFM-OLD (host) and FMM (Docker, its levels);
reused: T-SP, L1, FP-M, HTMM (amend06/main), ST-M (amend06/stm).

Gates (any failure stops before anything is scored against the labels):
  repro   len_f of every new row == confirm/tn12 (FMM: confirm/fmm), reused rows == confirm/
          {tn12,stm,htmm}, <= 1e-9;
  labels  reference scores and human-label F of the amend06 rows == amendment 06 output.
Tables: X - T-SP and L1 - X for every other method with B_AB (six-level mean and per level;
FMM on its levels and their mean), rankings of the 13 six-level methods and, at the FMM levels,
of all 14. Paired trip bootstrap 10,000, seed 0.

    uv run python scripts/rest_blind.py score --labels data/porto/blind-labels \
        --ids data/porto/blind300.csv --graph data/porto/porto_drive.pkl \
        --new runs/h1v2-porto/amend07a/rest/trips.parquet \
        --fmm runs/h1v2-porto/amend07a/fmm/trips.parquet \
        --a06 runs/h1v2-porto/amend06 --confirm runs/h1v2-porto/confirm \
        --out runs/h1v2-porto/amend07a/score/rest
"""

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd


def _load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parent / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


e1 = _load("e1_blind")
e2 = e1.e2
NEW = ["T-K", "L0", "L2", "L2tau", "L3", "Lalt", "GREEDY-SP", "EFM-OLD"]
REUSED = ["T-SP", "L1", "FP-M", "ST-M", "HTMM"]
SIX = ["T-SP", "T-K", "L0", "L1", "L2", "L2tau", "L3", "Lalt", "GREEDY-SP", "EFM-OLD", "FP-M"]
SIX += ["ST-M", "HTMM"]
NAME = {
    "T-K": "HMM-KShortest",
    "L0": "HMM-Candidates",
    "L2": "HMM-Fixed",
    "L2tau": "HMM-Fixed+τ",
    "L3": "HMM-Support",
    "Lalt": "HMM-SupportExp",
    "GREEDY-SP": "GREEDY-SP",
    "EFM-OLD": "EFM",
    "FMM": "FMM",
}
e2.NAME.update(NAME)
LEVELS = e2.LEVELS


def pairs_for(methods: list[str]) -> list[tuple[str, str]]:
    """X - T-SP and L1 - X for every method X other than T-SP and L1."""
    out = []
    for x in methods:
        if x in ("T-SP", "L1"):
            continue
        out += [(x, "T-SP"), ("L1", x)]
    return out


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
    a06, cf = Path(a.a06), Path(a.confirm)
    new = e1.read_runs([a.new], cols, trips)
    fmm = e1.read_runs([a.fmm], cols, trips)
    reuse = e1.read_runs(
        [str(a06 / "main/trips.parquet"), str(a06 / "stm/trips.parquet")], cols, trips
    )
    old = e1.read_runs(
        [str(cf / f"{r}/trips.parquet") for r in ("tn12", "stm", "htmm", "fmm")], okey, trips
    )
    repro = {
        "new": e2.repro_check(new, old),
        "fmm": e2.repro_check(fmm, old),
        "amend06": e2.repro_check(reuse, old),
    }
    repro["new"]["methods"] = sorted(new.method.unique())
    repro["fmm"]["levels"] = sorted(fmm.level.unique())
    repro["passed"] = all(v["passed"] for v in repro.values() if isinstance(v, dict))
    (out.parent / f"{out.name}-repro.json").write_text(json.dumps(repro, indent=1))
    print("repro", json.dumps(repro))
    if not repro["passed"]:
        sys.exit("STOP: reproduction check failed; nothing scored against the labels")
    if sorted(new.method.unique()) != sorted(NEW) or list(fmm.method.unique()) != ["FMM"]:
        sys.exit("STOP: unexpected methods in the new runs")

    runs = pd.concat([reuse, new, fmm], ignore_index=True)
    g = load_graph(a.graph)
    sc, refs = e2.score_rows(g, runs, labels)
    lc = e1.label_check(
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
    sc["cell"] = sc.level
    fmm_levels = [lv for lv in LEVELS if lv in set(fmm.level)]

    flags = use.set_index("trip_id")[["has_u", "has_k"]]
    subsets = {"all": sorted(trips), "complete": sorted(flags.index[~flags.has_u & ~flags.has_k])}
    means, con, ranks, info_n = [], [], [], {}
    for sub, tids in subsets.items():
        part = sc[sc.trip_id.isin(tids)]
        # (1) 13 methods, six levels
        full = e2.complete_trips(part, LEVELS, SIX)
        p6 = part[part.trip_id.isin(full) & part.method.isin(SIX)]
        mm, cc, rr = e2.contrast_tables(p6, LEVELS, pairs_for(SIX), SIX)
        # (2) FMM levels: all 14 methods
        allm = SIX + ["FMM"]
        full_f = e2.complete_trips(part, fmm_levels, allm)
        pf = part[part.trip_id.isin(full_f) & part.cell.isin(fmm_levels)]
        mf, cf_, rf = e2.contrast_tables(pf, fmm_levels, pairs_for(["FMM"]), allm)
        info_n[sub] = dict(
            trips=len(tids), six=len(full), fmm_levels=len(full_f), dropped=len(tids) - len(full)
        )
        means += [dict(subset=sub, block="six") | x for x in mm]
        means += [dict(subset=sub, block="fmm") | x for x in mf if x["method"] == "FMM"]
        con += [dict(subset=sub, block="six") | x for x in cc]
        con += [dict(subset=sub, block="fmm") | x for x in cf_]
        ranks += [dict(subset=sub, block="six") | x for x in rr]
        ranks += [dict(subset=sub, block="fmm") | x for x in rf]
    means, con, ranks = pd.DataFrame(means), pd.DataFrame(con), pd.DataFrame(ranks)
    for df, name in ((means, "means"), (con, "contrasts"), (ranks, "ranks")):
        df.to_csv(out.parent / f"{out.name}-{name}.csv", index=False)
    info = dict(
        ids=f"{a.ids} sha256 {hashlib.sha256(Path(a.ids).read_bytes()).hexdigest()[:16]}",
        labels_used=len(labels),
        trips_with_u=int(use.has_u.sum()),
        trips_with_k=int(use.has_k.sum()),
        fmm_levels=",".join(fmm_levels),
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
    con_v = con_v[["subset", "block", "cell", "contrast", "n", "ref", "hum", "bab"]]
    e2.write_md(
        out.parent / f"{out.name}-summary.md",
        "Remaining H1-v2 methods, blind labels (amendment 07a)",
        info,
        [
            ("Mean F", means),
            ("Contrasts (* = CI excludes 0)", con_v),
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
    p.add_argument("--new", required=True, help="trips.parquet of the new host run")
    p.add_argument("--fmm", required=True, help="trips.parquet of the FMM run")
    p.add_argument("--a06", required=True, help="runs/h1v2-<city>/amend06")
    p.add_argument("--confirm", required=True, help="runs/h1v2-<city>/confirm")
    p.add_argument("--out", required=True, help="output prefix")
    a = ap.parse_args()
    {"score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
