"""Porto half of the manual-label table (Sect. "Comparison with Manual Route Labels") and the Porto
numbers quoted in its text, from the stored per-trip scores against the 300 blind labels.

Inputs (release bundle): runs/h1v2-porto/amend06/score/{main,mask}-{trip,ref}-scores.parquet,
amend07/score/e1-trip-scores.parquet, amend07a/score/rest-trip-scores.parquet; and
data/porto/blind300.csv (status and U/K flags of the 300 trips). The trip scores are what
`scripts/e2_blind.py score`, `scripts/e1_blind.py score` and `scripts/rest_blind.py score` write;
re-scoring them from the labels needs the road graph (`make score-blind`). Contrasts, subsets and
bootstrap (10,000 resamples, seed 0 per contrast) reuse the functions of those scripts.

Columns: Label = contrast against labels; B = against references minus against labels; No U = B
on trips without parts not placed on the graph (and without uncertain edges; none in Porto).

    uv run python reproduce/human.py            # writes reproduce/out/human.csv, checks against the paper
"""

from __future__ import annotations

import sys

import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import DATA, RUNS, out, script  # noqa: E402

rest = script("rest_blind")  # loads e1_blind and e2_blind from scripts/
e1, e2 = rest.e1, rest.e2
LEVELS = e2.LEVELS
PATTERNS = "uniform,block1"
EXPECTED = __import__("pathlib").Path(__file__).resolve().parent / "expected" / "human.csv"


def subsets() -> tuple[dict[str, list[int]], pd.DataFrame]:
    ids = pd.read_csv(DATA / "blind300.csv")
    use = ids[ids.status == "done"].set_index("trip_id")
    sub = {
        "all": sorted(use.index),
        "complete": sorted(use.index[~use.has_u & ~use.has_k]),
    }
    return sub, use


def pick(con: pd.DataFrame, contrast: str, cell: str = "mean") -> pd.Series:
    r = con[(con.contrast == contrast) & (con.cell == cell)]
    assert len(r) == 1, (contrast, cell, len(r))
    return r.iloc[0]


def main_condition(sub: dict) -> dict[str, pd.DataFrame]:
    """Rows 1, 3, 4: T-SP, HMM-Select, FP-M, ST-M, HTMM in the main condition (6 levels)."""
    sc = pd.read_parquet(RUNS / "amend06/score/main-trip-scores.parquet")
    sc["cell"] = sc.level
    res = {}
    for s, tids in sub.items():
        part = sc[sc.trip_id.isin(tids)]
        full = e2.complete_trips(part, LEVELS, e2.METHODS)
        part = part[part.trip_id.isin(full)]
        res[s] = pd.DataFrame(e2.contrast_tables(part, LEVELS, e2.PAIRS, e2.METHODS)[1])
    return res


def rest_methods(sub: dict) -> dict[str, pd.DataFrame]:
    """Row 2 and the text: HMM-Select against the other HMM variants (13 methods, 6 levels)."""
    sc = pd.read_parquet(RUNS / "amend07a/score/rest-trip-scores.parquet")
    sc["cell"] = sc.level
    pairs = [("L1", m) for m in ("L2", "L2tau", "L3", "Lalt")]
    pairs += [(m, "T-SP") for m in ("L2", "L2tau", "L3", "Lalt")]
    res = {}
    for s, tids in sub.items():
        part = sc[sc.trip_id.isin(tids)]
        full = e2.complete_trips(part, LEVELS, rest.SIX)  # same trip set as rest_blind.py
        part = part[part.trip_id.isin(full) & part.method.isin(rest.SIX)]
        # only the needed pairs: each contrast is bootstrapped with its own seed-0 generator,
        # so the values equal those of the full run
        methods = sorted({m for p in pairs for m in p})
        res[s] = pd.DataFrame(e2.contrast_tables(part, LEVELS, pairs, methods)[1])
    return res


def dense_history(sub: dict) -> dict[str, pd.DataFrame]:
    """Rows 5 to 8: E1 with dense history (suffix :D) against the main condition."""
    sc = pd.read_parquet(RUNS / "amend07/score/e1-trip-scores.parquet")
    sc["cell"] = sc.level
    res = {}
    for s, tids in sub.items():
        part = sc[sc.trip_id.isin(tids)]
        full = e2.complete_trips(part, LEVELS, e1.ALL)
        res[s] = pd.DataFrame(e1.contrast_rows(part[part.trip_id.isin(full)]))
    return res


def masks(sub: dict) -> dict[str, pd.DataFrame]:
    """E2 row: long trips among the 300, block minus uniform masks (mean over 3 reps per cell)."""
    sc = pd.read_parquet(RUNS / "amend06/score/mask-trip-scores.parquet")
    meta = sc.level.str.slice(3).astype(float).astype(int).map(e2.mask_meta)
    sc["pattern"] = meta.map(lambda x: x[0])
    sc["dt"] = meta.map(lambda x: x[1])
    sc = sc[sc.pattern.isin(PATTERNS.split(","))]
    cols = ["f_ref", "f_hum", "ord_f_ref", "ord_f_hum"]
    sc = sc.groupby(["method", "pattern", "dt", "trip_id"])[cols].mean().reset_index()
    sc["cell"] = sc.pattern + "@" + sc.dt.astype(int).astype(str)
    cells = [f"{p}@{int(d)}" for p in PATTERNS.split(",") for d in e2.DTS]
    ge5 = sorted(set(sc.trip_id))
    res = {}
    for s, tids in {"all": ge5, "complete": sorted(set(ge5) & set(sub["complete"]))}.items():
        part = sc[sc.trip_id.isin(tids)]
        full = e2.complete_trips(part, cells, e2.METHODS)
        part = part[part.trip_id.isin(full)]
        res[s] = pd.DataFrame(e2.pattern_diffs(part, full, PATTERNS))
    return res


def table_rows(m, r, d, k) -> list[dict]:
    spec = [
        (1, m, "L1 - T-SP", "mean"),
        (2, r, "L1 - L2", "mean"),
        (3, m, "L1 - ST-M", "mean"),
        (4, m, "L1 - FP-M", "mean"),
        (5, d, "G FP-M", "mean"),
        (6, d, "G FP-M - G HTMM", "mean"),
        (7, d, "L1:D - FP-M:D", "mean"),
        (8, d, "HTMM:D - T-SP", "mean"),
        (9, k, "L1 - FP-M", "block1-uniform@60"),
    ]
    rows = []
    for row, src, contrast, cell in spec:
        a, c = pick(src["all"], contrast, cell), pick(src["complete"], contrast, cell)
        rows.append(
            dict(
                row=row,
                contrast=contrast,
                cell=cell,
                n=int(a.n),
                n_no_u=int(c.n),
                label=a.hum,
                label_lo=a.hum_lo,
                label_hi=a.hum_hi,
                b=a.bab,
                b_lo=a.bab_lo,
                b_hi=a.bab_hi,
                no_u=c.bab,
                no_u_lo=c.bab_lo,
                no_u_hi=c.bab_hi,
                f_ref_label=a.ref,
            )
        )
    return rows


def fmt(x: float) -> str:
    """Paper style: sign, no leading zero, 4 decimals."""
    s = f"{x:+.4f}".replace("0.", ".", 1)
    return "-.0000" if s == "-.0000" else s


def excl0(lo: float, hi: float) -> int:
    return int(lo > 0 or hi < 0)


def check_table(t: pd.DataFrame) -> int:
    exp = pd.read_csv(EXPECTED, dtype=str).set_index("row")
    missing = set(exp.index) ^ {str(r) for r in t.row}
    bad = len(missing)
    if missing:
        print(f"BAD rows in only one of expected / computed: {sorted(missing)}")
    for r in t.itertuples():
        e = exp.loc[str(r.row)]
        got = {
            "label": fmt(r.label),
            "label_lo": fmt(r.label_lo),
            "label_hi": fmt(r.label_hi),
            "label_bold": str(excl0(r.label_lo, r.label_hi)),
            "b": fmt(r.b),
            "b_lo": fmt(r.b_lo),
            "b_hi": fmt(r.b_hi),
            "b_bold": str(excl0(r.b_lo, r.b_hi)),
            "no_u": fmt(r.no_u),
            "no_u_bold": str(excl0(r.no_u_lo, r.no_u_hi)),
        }
        for k, v in got.items():
            want = e[k] if k.endswith("bold") or e[k].startswith(("+", "-")) else "+" + e[k]
            ok = v == want
            bad += not ok
            print(f"{'ok ' if ok else 'BAD'} row {r.row} {k:10s} paper {e[k]:>7s} computed {v}")
    return bad


def check_text(m, r, d, k, refs: pd.DataFrame, use: pd.DataFrame, t: pd.DataFrame) -> int:
    """Porto numbers quoted in the text of the manual-label section."""
    checks = []
    checks.append(("trips with parts not placed on the graph = 41", int(use.has_u.sum()) == 41))
    checks.append(("trips without them = 259", int((~use.has_u & ~use.has_k).sum()) == 259))
    f = refs.f.mean()
    checks.append((f"references against labels F = 0.957 ({f:.4f})", f"{f:.3f}" == "0.957"))
    b = pick(m["all"], "L1 - T-SP")
    checks.append((f"|B| < 0.001 for HMM-Select - HMM-Shortest ({b.bab:+.4f})", abs(b.bab) < 0.001))
    per = [pick(m["all"], "L1 - T-SP", c).bab for c in LEVELS]
    checks.append((f"|B| <= 0.01 at every interval (max {max(map(abs, per)):.4f})",
                   max(map(abs, per)) <= 0.01))
    for v in ("L2", "L2tau", "L3", "Lalt"):
        x = pick(r["all"], f"{v} - T-SP")
        checks.append((f"{v} exceeds HMM-Shortest against labels ({x.hum:+.4f})", x.hum > 0))
    for v in ("L2", "L3", "Lalt"):
        x = pick(r["all"], f"L1 - {v}")
        ok = x.hum <= 0.0023 + 5e-5 and x.hum_lo <= 0 <= x.hum_hi
        checks.append((f"HMM-Select - {v} <= 0.0023, CI includes 0 ({x.hum:+.4f})", ok))
    x = pick(r["all"], "L1 - L2tau")
    checks.append((f"HMM-Select - HMM-Fixed+tau = 0.006 ({x.hum:+.4f})", f"{x.hum:.3f}" == "0.006"))
    g = pick(d["all"], "G FP-M")
    checks.append((f"dense-history gain of FP-Matching = 0.045 ({g.hum:.4f})", f"{g.hum:.3f}" == "0.045"))
    infl = g.bab / g.hum
    checks.append((f"references inflate this gain by 13 to 15% ({100 * infl:.1f}%)",
                   13 <= round(100 * infl) <= 15))
    x = pick(m["complete"], "L1 - FP-M", "dt=30.0")
    y = pick(m["all"], "L1 - FP-M", "dt=30.0")
    checks.append((f"30 s bias favors FP-Matching ({y.bab:+.4f}), below 0.003 without U ({x.bab:+.4f})",
                   y.bab < 0 and abs(x.bab) < 0.003))
    for row in (7, 8):
        z = t[t.row == row].iloc[0]
        checks.append((f"row {row}: dense-history bias below 0.003 without U ({z.no_u:+.4f})",
                       abs(z.no_u) < 0.003))
    e2b = [pick(k["all"], "L1 - FP-M", f"block1-uniform@{int(v)}").bab for v in e2.DTS]
    checks.append((f"E2 effect of one long gap |B| <= 0.0021 from 60 to 180 s "
                   f"({', '.join(f'{v:+.4f}' for v in e2b)})",
                   max(round(abs(v), 4) for v in e2b) <= 0.0021))
    bad = 0
    for msg, ok in checks:
        bad += not ok
        print(f"{'ok ' if ok else 'BAD'} text: {msg}")
    return bad


def main() -> None:
    sub, use = subsets()
    m, r, d, k = main_condition(sub), rest_methods(sub), dense_history(sub), masks(sub)
    t = pd.DataFrame(table_rows(m, r, d, k))
    t.to_csv(out("human.csv"), index=False)
    refs = pd.read_parquet(RUNS / "amend06/score/main-ref-scores.parquet")
    bad = check_table(t) + check_text(m, r, d, k, refs, use, t)
    print(f"wrote {out('human.csv')}; {bad} mismatches")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
