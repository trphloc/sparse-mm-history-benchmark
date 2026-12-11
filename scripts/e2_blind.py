"""E2 with blind human labels (amendment 06): rescore saved routes.

Three steps (all read-only on the labels):

  ids    presentation order of the labeling tool (random.Random(f"order-{order_key}") over the
         task list in sample.json; the tool keyed the shuffle with the labeler's login, kept here
         as ORDER_KEY), stopping rule = the first N consecutive trips with a saved label;
         writes the id CSV (trip_id, rank = position) and a JSON summary.
  masks  E2 masks (scripts/e2_masks.py, same seed) for the ids in the ge5 cohort; checks
         them against the stored E2 masks on the overlapping trips before keeping the patterns
         asked for.
  score  reproduction gate (len_f of the new run == stored run, <= 1e-9), then every saved
         predicted route and the dense reference are scored against the human label (known
         edges: U = -1 dropped, K edges kept). Paired trip bootstrap (10,000, seed 0):
         contrasts by reference and by human label, B_AB = contrast_ref - contrast_human,
         rankings. Writes per-trip scores and aggregate CSV / Markdown.

    uv run python scripts/e2_blind.py ids --labels data/porto/blind-labels \
        --n 300 --out data/porto/blind300.csv
    uv run python scripts/e2_blind.py score --kind main --labels data/porto/blind-labels \
        --ids data/porto/blind300.csv --graph data/porto/porto_drive.pkl \
        --new runs/.../main/trips.parquet,runs/.../stm/trips.parquet \
        --old runs/h1v2-porto/confirm/tn12/trips.parquet,... --out runs/.../score/main
"""

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

METHODS = ["T-SP", "L1", "FP-M", "ST-M", "HTMM"]
NAME = {"T-SP": "HMM-Shortest", "L1": "HMM-Select", "FP-M": "FP-M", "ST-M": "ST-M", "HTMM": "HTMM"}
PAIRS = [
    ("L1", "T-SP"),
    ("L1", "FP-M"),
    ("L1", "ST-M"),
    ("L1", "HTMM"),
    ("FP-M", "T-SP"),
    ("HTMM", "T-SP"),
]
MASK_PAIRS = [("L1", "FP-M"), ("HTMM", "T-SP")]
LEVELS = ["dt=30.0", "dt=60.0", "dt=120.0", "dt=180.0", "dt=240.0", "dt=300.0"]
PATTERNS = ["uniform", "random", "block1", "block3"]  # as scripts/e2_masks.py
DTS = [60.0, 120.0, 180.0]
REPS = 3
UNKNOWN = -1
TOL = 1e-9


# ---------------------------------------------------------------- ids / stopping rule
ORDER_KEY = "loc"  # key of the labeling tool's task shuffle; blind300.csv depends on it


def presentation_order(task_ids: list[int], labeler: str) -> list[int]:
    """Order in which the labeling tool shows the tasks to the login ``labeler``."""
    order = list(task_ids)
    random.Random(f"order-{labeler}").shuffle(order)
    return order


def consecutive_prefix(order: list[int], saved: dict[int, str]) -> tuple[list[int], list[int]]:
    """First N trips of ``order`` that all have a saved label, and saved trips after the prefix."""
    n = 0
    while n < len(order) and order[n] in saved:
        n += 1
    return order[:n], [t for t in order[n:] if t in saved]


def read_labels(labels_dir: Path, labeler: str) -> dict[int, dict]:
    return {int(f.stem): json.loads(f.read_text()) for f in (labels_dir / labeler).glob("*.json")}


def cmd_ids(a) -> None:
    labels_dir = Path(a.labels)
    meta = json.loads((labels_dir / "sample.json").read_text())
    order = presentation_order([t["trip_id"] for t in meta["trips"]], ORDER_KEY)
    labs = read_labels(labels_dir, a.labeler)
    prefix, beyond = consecutive_prefix(order, {k: v["status"] for k, v in labs.items()})
    if a.n:
        if len(prefix) < a.n:
            sys.exit(f"only {len(prefix)} consecutive labels, {a.n} asked")
        prefix = prefix[: a.n]
    rows = []
    for i, t in enumerate(prefix):
        x = labs[t]
        rows.append(
            dict(
                trip_id=t,
                rank=i,
                status=x["status"],
                has_u=UNKNOWN in x["route"],
                has_k=bool(x.get("uncertain_edges")),
            )
        )
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    graph_sha = {x.get("graph_sha256") for x in labs.values()}
    summary = dict(
        tasks=len(order),
        labels=len(labs),
        n=len(df),
        beyond_prefix=len(beyond),
        done=int((df.status == "done").sum()),
        cannot=int((df.status != "done").sum()),
        with_u=int(df.has_u.sum()),
        with_k=int(df.has_k.sum()),
        modes=sorted({str(x.get("mode")) for x in labs.values()}),
        machine_initialized=int(sum(bool(x.get("initial_route")) for x in labs.values())),
        graph_sha256=sorted(graph_sha),
        sample_graph_sha256=meta.get("graph_sha256"),
        sample_sha256=hashlib.sha256((labels_dir / "sample.json").read_bytes()).hexdigest(),
        ids_sha256=hashlib.sha256(Path(a.out).read_bytes()).hexdigest(),
    )
    if a.n and summary["beyond_prefix"]:
        summary["note"] = "labels after the prefix exist; excluded by the stopping rule"
    Path(a.out).with_suffix(".json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    if graph_sha != {meta.get("graph_sha256")}:
        sys.exit("label graph_sha256 differs from sample.json")
    if summary["machine_initialized"] or summary["modes"] != ["blind"]:
        sys.exit("non-blind labels in the set")


# ---------------------------------------------------------------- masks
def mask_meta(mask_id: int) -> tuple[str, float, int]:
    """Inverse of e2_masks.mask_id: (pattern, dt, rep)."""
    return PATTERNS[mask_id // (len(DTS) * REPS)], DTS[(mask_id // REPS) % len(DTS)], mask_id % REPS


def same_masks(new: pd.DataFrame, old: pd.DataFrame) -> tuple[int, int]:
    """(compared, differing) masks on the (trip_id, mask_id) present in both."""
    m = new.merge(old, on=["trip_id", "mask_id"], suffixes=("", "_old"))
    diff = sum(
        (r.ok != r.ok_old) or (list(r.keep) != list(r.keep_old)) or (r.n != r.n_old)
        for r in m.itertuples()
    )
    return len(m), int(diff)


def cmd_masks(a) -> None:
    import importlib.util

    from hmm_hist.data import unlock_test
    from hmm_hist.realdata import load_dev

    spec = importlib.util.spec_from_file_location("e2_masks", Path(__file__).parent / "e2_masks.py")
    e5 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(e5)
    unlock_test(a.prereg or None)
    ids = set(pd.read_csv(a.ids).trip_id)
    man = pd.read_csv(a.manifest)
    ids &= set(man[man["rank"] < a.top].trip_id)
    trips = load_dev(a.pgt, a.trips, "all", 0, sorted(ids))
    df = pd.DataFrame([r for tr in trips for r in e5.masks_for(tr, a.seed)])
    old = pd.read_parquet(a.check_against)
    compared, differing = same_masks(df, old)
    overlap = len(set(df.trip_id) & set(old.trip_id))
    keep = df[df.pattern.isin(a.patterns.split(","))].reset_index(drop=True)
    keep.to_parquet(a.out)
    summary = dict(
        ids_in_cohort=len(ids),
        trips=len(trips),
        masks_all=len(df),
        masks_kept=len(keep),
        dropped=int((~keep.ok).sum()),
        check_overlap_trips=overlap,
        check_masks_compared=compared,
        check_masks_differing=differing,
        stored_sha256=hashlib.sha256(Path(a.check_against).read_bytes()).hexdigest(),
        out_sha256=hashlib.sha256(Path(a.out).read_bytes()).hexdigest(),
    )
    Path(a.out).with_suffix(".json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    if differing or compared == 0:
        sys.exit("masks do not reproduce the stored E5 masks")


# ---------------------------------------------------------------- scoring
def known_edges(route) -> list[int]:
    return [int(e) for e in route if e != UNKNOWN]


def repro_check(new: pd.DataFrame, old: pd.DataFrame, only: dict | None = None) -> dict:
    """len_f of the new run against the stored run, per (method, level, trip_id).

    ``only``: method -> allowed trip ids (rows of other trips are not expected in ``old``)."""
    key = ["method", "level", "trip_id"]
    m = new[key + ["len_f"]].merge(old[key + ["len_f"]], on=key, how="left", suffixes=("", "_old"))
    if only:
        ok = pd.Series(True, index=m.index)
        for meth, allowed in only.items():
            ok &= ~(m.method == meth) | m.trip_id.isin(allowed)
        m = m[ok]
    d = (m.len_f - m.len_f_old).abs()
    return dict(
        rows=len(m),
        missing_old=int(m.len_f_old.isna().sum()),
        max_abs_diff=float(d.max()) if len(m) else float("nan"),
        n_diff_gt_tol=int((d > TOL).sum()),
        passed=bool(len(m) and m.len_f_old.notna().all() and (d <= TOL).all()),
    )


def score_rows(
    g, runs: pd.DataFrame, labels: dict[int, list[int]]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per (method, level, trip) scores against the human label; per-trip reference scores."""
    from hmm_hist.metrics import length_prf, order_prf

    refs = runs.groupby("trip_id").route_ref.agg(lambda s: {tuple(x) for x in s})
    bad = refs[refs.map(len) != 1]
    if len(bad):
        raise ValueError(f"route_ref differs between rows of {len(bad)} trips")
    ref_rows = []
    for tid, rs in refs.items():
        ref = list(next(iter(rs)))
        hum = labels[tid]
        p, r, f = length_prf(g, ref, hum)
        op, orr, of = order_prf(g, ref, hum)
        ref_rows.append(dict(trip_id=tid, p=p, r=r, f=f, ord_p=op, ord_r=orr, ord_f=of))
    out = []
    for row in runs.itertuples():
        hum = labels[row.trip_id]
        pred = list(row.route_pred)
        p, r, f = length_prf(g, pred, hum)
        of = order_prf(g, pred, hum)[2]
        out.append(
            dict(
                method=row.method,
                level=row.level,
                trip_id=row.trip_id,
                f_ref=row.len_f,
                ord_f_ref=row.ord_f,
                p_hum=p,
                r_hum=r,
                f_hum=f,
                ord_f_hum=of,
            )
        )
    return pd.DataFrame(out), pd.DataFrame(ref_rows)


def boot(d: np.ndarray, n: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """Mean and paired trip bootstrap 95% percentile CI (fresh generator per call, as amend05)."""
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    b = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def complete_trips(sc: pd.DataFrame, cells: list[str], methods: list[str]) -> list[int]:
    """Trips with a row for every (method, cell)."""
    c = sc[sc.method.isin(methods) & sc.cell.isin(cells)].groupby("trip_id").size()
    return sorted(c.index[c == len(cells) * len(methods)])


def contrast_tables(sc: pd.DataFrame, cells: list[str], pairs, methods) -> tuple[list, list, list]:
    """sc has columns method, cell, trip_id, f_ref, f_hum (+ ord_*), one row per trip and cell."""
    means, contrasts, ranks = [], [], []
    wide = {
        src: sc.pivot_table(index=["trip_id", "cell"], columns="method", values=f"f_{src}")
        for src in ("ref", "hum")
    }
    wide_o = {
        src: sc.pivot_table(index=["trip_id", "cell"], columns="method", values=f"ord_f_{src}")
        for src in ("ref", "hum")
    }
    views = [
        (
            c,
            {s: w.xs(c, level=1) for s, w in wide.items()},
            {s: w.xs(c, level=1) for s, w in wide_o.items()},
        )
        for c in cells
    ]
    if len(cells) > 1:
        views.insert(
            0,
            (
                "mean",
                {s: w.groupby(level=0).mean() for s, w in wide.items()},
                {s: w.groupby(level=0).mean() for s, w in wide_o.items()},
            ),
        )
    for cell, w, wo in views:
        n = len(w["ref"])
        for m in methods:
            means.append(
                dict(
                    cell=cell,
                    method=m,
                    n=n,
                    f_ref=w["ref"][m].mean(),
                    f_hum=w["hum"][m].mean(),
                    ord_f_ref=wo["ref"][m].mean(),
                    ord_f_hum=wo["hum"][m].mean(),
                )
            )
        for a_, b_ in pairs:
            d_ref = (w["ref"][a_] - w["ref"][b_]).to_numpy()
            d_hum = (w["hum"][a_] - w["hum"][b_]).to_numpy()
            r = dict(cell=cell, contrast=f"{a_} - {b_}", n=n)
            for k, d in (("ref", d_ref), ("hum", d_hum), ("bab", d_ref - d_hum)):
                r[k], r[f"{k}_lo"], r[f"{k}_hi"] = boot(d)
            contrasts.append(r)
        if cell == "mean":
            continue
        o_ref = w["ref"][methods].mean().sort_values(ascending=False).index.tolist()
        o_hum = w["hum"][methods].mean().sort_values(ascending=False).index.tolist()
        flips = []
        for i, a_ in enumerate(methods):
            for b_ in methods[i + 1 :]:
                er = boot((w["ref"][a_] - w["ref"][b_]).to_numpy())
                eh = boot((w["hum"][a_] - w["hum"][b_]).to_numpy())
                if np.sign(er[0]) != np.sign(eh[0]):
                    sig = (er[1] > 0 or er[2] < 0) and (eh[1] > 0 or eh[2] < 0)
                    flips.append(f"{NAME[a_]}/{NAME[b_]}{' (CI both)' if sig else ''}")
        ranks.append(
            dict(
                cell=cell,
                order_ref=" > ".join(NAME[x] for x in o_ref),
                order_hum=" > ".join(NAME[x] for x in o_hum),
                same=o_ref == o_hum,
                sign_flips="; ".join(flips),
            )
        )
    return means, contrasts, ranks


def pattern_diffs(part: pd.DataFrame, trips: list[int], patterns: str) -> list[dict]:
    """Second pattern minus first (block1 - uniform) of each method's F and of MASK_PAIRS
    contrasts, per dt, by reference and by human label, with B_AB."""
    p0, p1 = patterns.split(",")[:2]
    wide = {
        src: part.pivot_table(index="trip_id", columns=["cell", "method"], values=f"f_{src}").loc[
            trips
        ]
        for src in ("ref", "hum")
    }
    rows = []
    for d in DTS:
        c0, c1 = f"{p0}@{int(d)}", f"{p1}@{int(d)}"
        for x, y in [(m, None) for m in METHODS] + MASK_PAIRS:
            vals = {}
            for src, w in wide.items():
                v1 = w[(c1, x)] - (w[(c1, y)] if y else 0.0)
                v0 = w[(c0, x)] - (w[(c0, y)] if y else 0.0)
                vals[src] = (v1 - v0).to_numpy()
            r = dict(
                cell=f"{p1}-{p0}@{int(d)}", contrast=x + (f" - {y}" if y else ""), n=len(trips)
            )
            for k, dd in (
                ("ref", vals["ref"]),
                ("hum", vals["hum"]),
                ("bab", vals["ref"] - vals["hum"]),
            ):
                r[k], r[f"{k}_lo"], r[f"{k}_hi"] = boot(dd)
            rows.append(r)
    return rows


def ref_summary(refs: pd.DataFrame) -> dict:
    f = refs.f
    return dict(
        n=len(refs),
        p_mean=refs.p.mean(),
        r_mean=refs.r.mean(),
        f_mean=f.mean(),
        f_median=f.median(),
        f_p10=f.quantile(0.1),
        ord_f_mean=refs.ord_f.mean(),
        share_f_eq_1=float((f >= 1 - 1e-12).mean()),
        share_f_lt_090=float((f < 0.9).mean()),
    )


def fmt_ci(e, lo, hi) -> str:
    star = "*" if lo > 0 or hi < 0 else ""
    return f"{e:+.4f} [{lo:+.4f}; {hi:+.4f}]{star}"


def write_md(path: Path, title: str, info: dict, blocks: list[tuple[str, pd.DataFrame]]) -> None:
    lines = [f"# {title}", ""]
    lines += [f"- **{k}:** {v}" for k, v in info.items()] + [""]
    for head, df in blocks:
        lines += [f"## {head}", "", df.to_markdown(index=False, floatfmt=".4f"), ""]
    path.write_text("\n".join(lines))


def cmd_score(a) -> None:
    from hmm_hist.realdata import load_graph

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ids = pd.read_csv(a.ids)
    labs = read_labels(Path(a.labels), a.labeler)
    use = ids[ids.status == "done"]
    g = load_graph(a.graph)
    labels = {int(t): known_edges(labs[int(t)]["route"]) for t in use.trip_id}
    k_share = {}
    for t in use.trip_id:
        x = labs[int(t)]
        kn = known_edges(x["route"])
        tot = float(g.edge_len[kn].sum()) if kn else 0.0
        unc = set(x.get("uncertain_edges") or [])
        k_share[int(t)] = float(sum(g.edge_len[e] for e in kn if e in unc)) / tot if tot else 0.0
    cols = ["method", "level", "trip_id", "len_f", "ord_f", "route_pred", "route_ref"]
    new = pd.concat([pd.read_parquet(p, columns=cols) for p in a.new.split(",")], ignore_index=True)
    new = new[new.trip_id.isin(set(use.trip_id))]
    old = pd.concat(
        [
            pd.read_parquet(p, columns=["method", "level", "trip_id", "len_f"])
            for p in a.old.split(",")
        ],
        ignore_index=True,
    )
    if a.kind == "mask":
        old = old[old.trip_id.isin(set(new.trip_id))]
        only = {"L1": set(pd.read_csv(a.l1_ids).trip_id)} if a.l1_ids else None
        repro = repro_check(new[new.trip_id.isin(set(old.trip_id))], old, only)
        repro["overlap_trips"] = int(old.trip_id.nunique())
    else:
        repro = repro_check(new, old)
    (out.parent / f"{out.name}-repro.json").write_text(json.dumps(repro, indent=1))
    print("repro", json.dumps(repro))
    if not repro["passed"]:
        sys.exit("STOP: reproduction check failed; nothing scored against the labels")

    sc, refs = score_rows(g, new, labels)
    sc.to_parquet(out.parent / f"{out.name}-trip-scores.parquet")  # trip level: stays here
    refs.to_parquet(out.parent / f"{out.name}-ref-scores.parquet")
    flags = use.set_index("trip_id")[["has_u", "has_k"]]
    subsets = {"all": sorted(labels), "complete": sorted(flags.index[~flags.has_u & ~flags.has_k])}
    if a.ge5:
        man = pd.read_csv(a.ge5)
        subsets["ge5"] = sorted(set(labels) & set(man[man["rank"] < 15000].trip_id))
    if a.kind == "mask":
        meta = sc.level.str.slice(3).astype(float).astype(int).map(mask_meta)
        sc["pattern"] = meta.map(lambda x: x[0])
        sc["dt"] = meta.map(lambda x: x[1])
        sc = sc[sc.pattern.isin(a.patterns.split(","))]
        # trip score per (pattern, dt) = mean over the reps, as E5
        sc = (
            sc.groupby(["method", "pattern", "dt", "trip_id"])[
                ["f_ref", "f_hum", "ord_f_ref", "ord_f_hum"]
            ]
            .mean()
            .reset_index()
        )
        sc["cell"] = sc.pattern + "@" + sc.dt.astype(int).astype(str)
        cells = [f"{p}@{int(d)}" for p in a.patterns.split(",") for d in DTS]
        subsets = {"ge5": sorted(set(sc.trip_id))} | (
            {"complete": sorted(set(sc.trip_id) & set(subsets["complete"]))}
        )
    else:
        sc["cell"] = sc.level
        cells = LEVELS
    all_means, all_con, all_rank, info_n = [], [], [], {}
    for sub, tids in subsets.items():
        part = sc[sc.trip_id.isin(tids)]
        full = complete_trips(part, cells, METHODS)
        info_n[sub] = dict(trips=len(tids), complete_cells=len(full), dropped=len(tids) - len(full))
        part = part[part.trip_id.isin(full)]
        mm, cc, rr = contrast_tables(part, cells, PAIRS, METHODS)
        for lst, tgt in ((mm, all_means), (cc, all_con), (rr, all_rank)):
            tgt += [dict(subset=sub) | x for x in lst]
        if a.kind == "mask":
            all_con += [dict(subset=sub) | r for r in pattern_diffs(part, full, a.patterns)]
    means, con, rank = pd.DataFrame(all_means), pd.DataFrame(all_con), pd.DataFrame(all_rank)
    means.to_csv(out.parent / f"{out.name}-means.csv", index=False)
    con.to_csv(out.parent / f"{out.name}-contrasts.csv", index=False)
    rank.to_csv(out.parent / f"{out.name}-ranks.csv", index=False)
    refsum = pd.DataFrame(
        [dict(subset=s) | ref_summary(refs[refs.trip_id.isin(t)]) for s, t in subsets.items()]
    )
    refsum.to_csv(out.parent / f"{out.name}-ref-vs-human.csv", index=False)
    ks = pd.Series(k_share)
    info = dict(
        kind=a.kind,
        ids=f"{a.ids} sha256 {hashlib.sha256(Path(a.ids).read_bytes()).hexdigest()[:16]}",
        labels_used=len(labels),
        trips_with_u=int(use.has_u.sum()),
        trips_with_k=int(use.has_k.sum()),
        k_length_share_mean=float(ks.mean()) if len(ks) else 0.0,
        subsets=json.dumps(info_n),
        repro=json.dumps(repro),
    )
    (out.parent / f"{out.name}-info.json").write_text(json.dumps(info, indent=1, default=str))
    con_v = con.copy()
    for k in ("ref", "hum", "bab"):
        con_v[k] = [
            fmt_ci(e, lo, hi)
            for e, lo, hi in zip(con[k], con[f"{k}_lo"], con[f"{k}_hi"], strict=True)
        ]
    con_v = con_v[["subset", "cell", "contrast", "n", "ref", "hum", "bab"]]
    write_md(
        out.parent / f"{out.name}-summary.md",
        f"E2 blind labels — {a.kind}",
        info,
        [
            ("Reference vs human label", refsum),
            ("Mean F", means),
            ("Contrasts (* = CI excludes 0)", con_v),
            ("Rankings", rank),
        ],
    )
    print(f"wrote {out.parent}/{out.name}-*")


def main() -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("ids")
    p.add_argument("--labels", required=True)
    p.add_argument("--labeler", default="author1")
    p.add_argument("--n", type=int, default=0, help="cap N (stopping rule)")
    p.add_argument("--out", required=True)
    p = sp.add_parser("masks")
    p.add_argument("--pgt", required=True)
    p.add_argument("--trips", required=True)
    p.add_argument("--ids", required=True)
    p.add_argument("--manifest", required=True, help="ge5 manifest")
    p.add_argument("--top", type=int, default=15000)
    p.add_argument("--seed", type=int, default=20261125)
    p.add_argument("--patterns", default="uniform,block1")
    p.add_argument("--check-against", required=True, help="stored E2 masks parquet")
    p.add_argument("--prereg", default="", help="protocol file to hash (optional)")
    p.add_argument("--out", required=True)
    p = sp.add_parser("score")
    p.add_argument("--kind", choices=["main", "mask"], required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--labeler", default="author1")
    p.add_argument("--ids", required=True)
    p.add_argument("--graph", required=True)
    p.add_argument("--new", required=True, help="comma list of new trips.parquet (with routes)")
    p.add_argument("--old", required=True, help="comma list of stored trips.parquet")
    p.add_argument("--l1-ids", default="", help="mask: trips of the stored L1 run")
    p.add_argument("--ge5", default="", help="main: ge5 manifest for the descriptive subset")
    p.add_argument("--patterns", default="uniform,block1")
    p.add_argument("--out", required=True, help="output prefix")
    a = ap.parse_args()
    {"ids": cmd_ids, "masks": cmd_masks, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
