"""Porto halves of tab:overall, tab:ablation, tab:intervals and the contrasts behind fig:intervals.

Main runs (runs/h1v2-porto/confirm/{tn12,stm,htmm,fmm}), cohorts all and ge5 (paper: All, Long),
15,000 selected trips each. Resolvable trips = trips scored for HMM-Shortest (T-SP) and HMM-Select
(L1) at all six intervals. Six-interval means leave FMM out (it covers 30 and 60 s only); FMM is
compared on the mean over its intervals. Paired trip bootstrap, 10,000 resamples, seed 0
(scripts/h1v2_report.py helpers).

Writes reproduce/out/main_contrasts.csv (every estimate) and tab_overall.csv, tab_ablation.csv,
tab_intervals.csv; checks against reproduce/expected/main_tables.csv. Exit code 1 on mismatch.

    uv run python reproduce/main_tables.py
"""

from __future__ import annotations

import sys

import pandas as pd

from common import LEVELS, ROOT, cohort, load_runs, out, script

h1 = script("h1v2_report")
MAIN_DIRS = ["confirm/tn12", "confirm/stm", "confirm/htmm", "confirm/fmm"]
EXTRA = [("L1", "ST-M"), ("L1", "FP-M"), ("L1", "FMM"), ("HTMM", "L1")]
NAMES = {
    "T-SP": "HMM-Shortest", "L1": "HMM-Select", "L0": "HMM-Candidates", "L2": "HMM-Fixed",
    "L2tau": "HMM-Fixed+tau", "L3": "HMM-Support", "Lalt": "HMM-SupportExp",
    "T-K": "Three shortest paths", "EFM-OLD": "EFM", "FP-M": "FP-Matching",
    "GREEDY-SP": "GREEDY-SP", "ST-M": "ST-M", "FMM": "FMM", "HTMM": "HTMM",
}


def main_run() -> pd.DataFrame:
    return load_runs(MAIN_DIRS)


def resolvable(sub: pd.DataFrame) -> pd.DataFrame:
    """Per-trip six-interval means (FMM left out) on trips scored for T-SP and L1."""
    return h1.per_trip(sub[sub.method != "FMM"]).dropna(subset=["T-SP", "L1"])


def contrasts(run: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for v in ("all", "ge5"):
        sub = run[run.trip_id.isin(set(cohort(v).trip_id))]
        p6 = resolvable(sub)
        methods = sorted(set(sub.method) - {"T-SP"})
        pairs6 = [(m, "T-SP") for m in methods if m != "FMM"] + [p for p in EXTRA if "FMM" not in p]
        for r in h1.contrast_rows(p6, pairs6, "6"):
            a, b = r["contrast"].split(" − ")
            rows.append(dict(cohort=v, level="6", a=a, b=b, Fa=p6[a].mean(), Fb=p6[b].mean(),
                             **{k: r[k] for k in ("n", "est", "lo", "hi")}))
        fmm_lv = tuple(x for x in LEVELS if h1.level_name(x) in set(sub[sub.method == "FMM"].level))
        pf = h1.per_trip(sub, fmm_lv).loc[lambda x: x.index.isin(p6.index)]
        for r in h1.contrast_rows(pf, [("L1", "FMM"), ("FMM", "T-SP")], "fmm"):
            a, b = r["contrast"].split(" − ")
            rows.append(dict(cohort=v, level="fmm", a=a, b=b, Fa=pf[a].mean(), Fb=pf[b].mean(),
                             **{k: r[k] for k in ("n", "est", "lo", "hi")}))
        for lv in LEVELS:
            pv = h1.per_trip(sub, (lv,)).loc[lambda x: x.index.isin(p6.index)]
            pairs = [(m, "T-SP") for m in methods if m in pv] + [p for p in EXTRA if p[0] in pv and p[1] in pv]
            for r in h1.contrast_rows(pv, pairs, str(lv)):
                a, b = r["contrast"].split(" − ")
                rows.append(dict(cohort=v, level=str(lv), a=a, b=b, Fa=pv[a].mean(), Fb=pv[b].mean(),
                                 **{k: r[k] for k in ("n", "est", "lo", "hi")}))
        print(f"{v}: {len(p6)} resolvable trips", flush=True)
    return pd.DataFrame(rows)


def lookup(c: pd.DataFrame) -> dict[str, float]:
    """Flat keys: <cohort>|<level>|<a>-<b>|<est|lo|hi|n>, <cohort>|<level>|F|<method>."""
    d: dict[str, float] = {}
    for r in c.itertuples():
        k = f"{r.cohort}|{r.level}|{r.a}-{r.b}"
        d[k + "|est"], d[k + "|lo"], d[k + "|hi"], d[k + "|n"] = r.est, r.lo, r.hi, r.n
        d[f"{r.cohort}|{r.level}|F|{r.a}"] = r.Fa
        d[f"{r.cohort}|{r.level}|F|{r.b}"] = r.Fb
    return d


def fmt(x: float, printed: str) -> str:
    """Format x with the decimals of the printed value; integers compare exactly."""
    s = printed.strip()
    if "." not in s:
        return str(int(round(x)))
    return f"{x:.{len(s.split('.')[1])}f}"


def norm(printed: str) -> str:
    s = printed.strip()
    if "." not in s:
        return str(int(s.replace(",", "")))
    return f"{float(s):.{len(s.split('.')[1])}f}"


def check(got: dict[str, float], expected: str) -> int:
    """Compare every expected cell; print a line per cell; return the number of mismatches."""
    exp = pd.read_csv(ROOT / "reproduce" / "expected" / expected, dtype=str, comment="#")
    bad = 0
    for e in exp.itertuples():
        if e.key not in got:
            print(f"MISSING {e.item}: {e.key}")
            bad += 1
            continue
        g, p = fmt(got[e.key], e.value), norm(e.value)
        ok = g == p
        bad += not ok
        print(f"{'ok  ' if ok else 'DIFF'} {e.item:<48} paper {e.value:>8}  computed {g}")
    print(f"{expected}: {len(exp) - bad}/{len(exp)} cells match")
    return bad


def tables(c: pd.DataFrame) -> None:
    d = lookup(c)

    def ci(v: str, a: str) -> str:
        k = f"{v}|6|{a}-T-SP"
        return f"{d[k + '|est']:+.4f} [{d[k + '|lo']:.4f}, {d[k + '|hi']:.4f}]"

    head = [dict(row="n", All=f"{d['all|6|L1-T-SP|n']:.0f}", Long=f"{d['ge5|6|L1-T-SP|n']:.0f}"),
            dict(row="HMM-Shortest F", All=f"{d['all|6|F|T-SP']:.4f}", Long=f"{d['ge5|6|F|T-SP']:.4f}")]
    over = ["L1", "ST-M", "FP-M", "EFM-OLD", "HTMM"]
    abl = ["L1", "L2", "L2tau", "L3", "Lalt", "L0", "T-K", "GREEDY-SP"]
    for name, ms in (("tab_overall.csv", over), ("tab_ablation.csv", abl)):
        rows = (head if name == "tab_overall.csv" else []) + [
            dict(row=NAMES[m], All=ci("all", m), Long=ci("ge5", m)) for m in ms]
        pd.DataFrame(rows).to_csv(out(name), index=False)
    rows = []
    for v in ("all", "ge5"):
        for m in ["T-SP", "L1", "ST-M", "FMM", "FP-M", "EFM-OLD", "HTMM"]:
            rows.append(dict(cohort=v, method=NAMES[m], **{
                f"{lv} s": (f"{d[f'{v}|{lv}|F|{m}']:.4f}" if f"{v}|{lv}|F|{m}" in d else "NE") for lv in LEVELS}))
    pd.DataFrame(rows).to_csv(out("tab_intervals.csv"), index=False)


def claims(c: pd.DataFrame) -> int:
    """Statements in the text that are not single numbers."""
    bad = 0
    d = lookup(c)
    for v in ("all", "ge5"):
        lo = min(d[f"{v}|{lv}|L1-T-SP|lo"] for lv in LEVELS)
        ok = lo > 0
        bad += not ok
        print(f"{'ok  ' if ok else 'DIFF'} HMM-Select minus HMM-Shortest has a positive lower bound at every interval ({v}): min lower bound {lo:.4f}")
        # bold in tab:intervals: highest of the listed methods per interval
        listed = ["T-SP", "L1", "ST-M", "FMM", "FP-M", "EFM-OLD", "HTMM"]
        best = []
        for lv in LEVELS:
            vals = {m: d[f"{v}|{lv}|F|{m}"] for m in listed if f"{v}|{lv}|F|{m}" in d}
            best.append(max(vals, key=vals.get))
        exp = ["ST-M", "L1", "L1", "FP-M", "FP-M", "FP-M"]
        ok = best == exp
        bad += not ok
        print(f"{'ok  ' if ok else 'DIFF'} bold cells in tab:intervals ({v}): {best}")
        soft = max(d[f"{v}|{lv}|F|{m}"] - max(d[f"{v}|{lv}|F|{x}"] for x in listed if f"{v}|{lv}|F|{x}" in d)
                   for lv in LEVELS for m in ("L2", "L2tau", "L3", "Lalt"))
        ok = round(soft, 4) <= 0.0006
        bad += not ok
        print(f"{'ok  ' if ok else 'DIFF'} soft scoring variants exceed the bold value by at most 0.0006 ({v}): {soft:+.4f}")
        top = max(LEVELS, key=lambda lv: d[f"{v}|{lv}|L1-T-SP|est"])
        print(f"     HMM-Select minus HMM-Shortest is largest at {top} s ({v})")
    return bad


def main() -> None:
    c = contrasts(main_run())
    c.to_csv(out("main_contrasts.csv"), index=False)
    tables(c)
    bad = check(lookup(c), "main_tables.csv") + claims(c)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
