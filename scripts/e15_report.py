"""Amendment 04 reports: E1 and E2 paired contrasts (E2 is called E5 in the code and run folders).

E1: methods matched with the fixed dense history (runs/h1v2-<city>/e1/test-*) carry the suffix
"·D"; the co-thinned H1-v2 runs (confirm/tn12, stm, htmm) keep their names. Per-trip length F is
averaged over the six levels (and reported per level) on the cohort's scorable trips, as in
h1v2_report.py; paired trip bootstrap, 10,000 resamples, seed 0.

E5: runs/h1v2-<city>/e5/test* on the masks of data/h1v2/<city>-e5-masks.parquet. Per trip,
pattern, density and method, F is averaged over the three reps; contrasts are paired by trip
(all masks of a trip in one cluster), 10,000 resamples, seed 0.

    python scripts/e15_report.py --city porto --what e1|e5
"""

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

_spec = importlib.util.spec_from_file_location(
    "h1v2_report", Path(__file__).resolve().parent / "h1v2_report.py"
)
h1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(h1)

E1_HIST = [("L1·D", "L1"), ("FP-M·D", "FP-M"), ("EFM-OLD·D", "EFM-OLD"), ("HTMM·D", "HTMM")]
E1_BETWEEN = [
    ("L1·D", "T-SP"),
    ("L1·D", "FP-M·D"),
    ("L1·D", "ST-M"),
    ("L1·D", "HTMM·D"),
    ("HTMM·D", "T-SP"),
    ("FP-M·D", "T-SP"),
]
E1_CO = [("L1", "T-SP"), ("L1", "FP-M"), ("L1", "HTMM"), ("HTMM", "T-SP")]
E5_BETWEEN = [("L1", "T-SP"), ("L1", "FP-M"), ("L1", "ST-M"), ("L1", "HTMM"), ("HTMM", "T-SP")]


def load(paths, suffix=""):
    out = []
    for p in paths:
        f = Path(p) / "trips.parquet"
        if f.is_file():
            d = pd.read_parquet(f).rename(columns={"len_f": "f"})
            if suffix:
                d = d.assign(method=d.method + suffix)
            out.append(d)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def table(rows, title):
    lines = [f"## {title}", "", "| Set | Contrast | n | Estimate [95% CI] | >= delta and lower bound > 0 |"]
    lines.append("|---|---|---|---|---|")
    for r in rows:
        ok = "yes" if r["est"] >= h1.DELTA and r["lo"] > 0 else "no"
        lines.append(
            f"| {r['set']} | {r['contrast']} | {r['n']} | "
            f"{r['est']:+.4f} [{r['lo']:+.4f}; {r['hi']:+.4f}] | {ok} |"
        )
    return lines + [""]


def e1(city: str) -> None:
    R = Path(f"runs/h1v2-{city}")
    co = load([R / "confirm/tn12", R / "confirm/stm", R / "confirm/htmm"])
    co = co[co.method.isin(["T-SP", "L1", "FP-M", "EFM-OLD", "ST-M", "HTMM"])]
    co = co.drop_duplicates(["method", "level", "trip_id"])
    de = load([R / "e1/test-fp", R / "e1/test-htmm", R / "e1/test-l1"], "·D")
    run = pd.concat([co, de], ignore_index=True)
    have = set(run.method)
    text, csv = [f"# E1 fixed history from dense GPS — {city}", ""], []
    text.append("Methods with results: " + ", ".join(sorted(have)))
    text.append("")
    for v in ("all", "ge5"):
        man = pd.read_csv(f"data/h1v2/{city}-test-manifest-{v}.csv")
        man = man[man["rank"] < 15000]
        sub = run[run.trip_id.isin(set(man.trip_id))]
        p6 = h1.per_trip(sub).dropna(subset=["T-SP"])
        rows = h1.contrast_rows(p6, E1_HIST, f"{v}, 6 levels")
        rows += h1.contrast_rows(p6, E1_BETWEEN + E1_CO, f"{v}, 6 levels")
        for lv in h1.LEVELS:
            pv = h1.per_trip(sub, (lv,)).loc[lambda x, i=p6.index: x.index.isin(i)]
            rows += h1.contrast_rows(pv, E1_HIST + E1_BETWEEN, f"{v}, {lv} s")
        means = (
            sub[sub.trip_id.isin(p6.index)]
            .pivot_table(index="method", columns="level", values="f")
            .rename(columns=lambda c: c.replace("dt=", "").replace(".0", " s"))
        )
        means = means[[f"{lv} s" for lv in h1.LEVELS if f"{lv} s" in means]]
        means["6 levels"] = p6.mean()
        text += [
            f"## Cohort {v}: {len(p6)} scorable trips",
            "",
            means.to_markdown(floatfmt=".4f"),
            "",
        ]
        text += table(rows, f"Contrast, cohort {v}")
        csv += [dict(r, cohort=v) for r in rows]
    out = R / "analysis"
    out.mkdir(exist_ok=True)
    (out / "report-e1.md").write_text("\n".join(text) + "\n")
    pd.DataFrame(csv).to_csv(out / "report-e1.csv", index=False)
    print("\n".join(text))


def e5(city: str) -> None:
    R = Path(f"runs/h1v2-{city}")
    run = load([R / "e5/test", R / "e5/test-htmm", R / "e5/test-stm"])
    mk = pd.read_parquet(f"data/h1v2/{city}-e5-masks.parquet")
    mk = mk[mk.ok][["trip_id", "mask_id", "pattern", "dt", "rep", "n", "max_gap"]]
    run = run.assign(mask_id=run.level.str.replace("mk=", "").astype(float).astype(int))
    run = run.merge(mk, on=["trip_id", "mask_id"], how="inner")
    w = run.pivot_table(
        index=["trip_id", "pattern", "dt"], columns="method", values="f", aggfunc="mean"
    )
    text = [f"# E2 masks with the same number of points — {city}", ""]
    text.append(
        f"Trips: {run.trip_id.nunique()}; masks used: {len(mk)}; "
        f"methods: {sorted(run.method.unique())}"
    )
    text.append("")
    means = w.groupby(["dt", "pattern"]).mean()
    text += [
        "## Mean F (mean of the 3 reps per trip)",
        "",
        means.to_markdown(floatfmt=".4f"),
        "",
    ]
    gaps = mk.groupby(["dt", "pattern"]).max_gap.median().unstack()
    text += ["## Longest gap (median, seconds)", "", gaps.to_markdown(floatfmt=".0f"), ""]
    rows = []
    for dt in sorted(w.index.get_level_values("dt").unique()):
        base = w.xs(("uniform", dt), level=("pattern", "dt"))
        for pat in ["random", "block1", "block3"]:
            cur = w.xs((pat, dt), level=("pattern", "dt"))
            common = cur.index.intersection(base.index)
            for m in w.columns:
                d = (cur.loc[common, m] - base.loc[common, m]).dropna().to_numpy()
                if len(d):
                    est, lo, hi = h1.boot_mean(d)
                    rows.append(
                        dict(
                            set=f"{int(dt)} s",
                            contrast=f"{m}: {pat} − uniform",
                            n=len(d),
                            est=est,
                            lo=lo,
                            hi=hi,
                        )
                    )
        for pat in ["uniform", "random", "block1", "block3"]:
            cur = w.xs((pat, dt), level=("pattern", "dt"))
            rows += h1.contrast_rows(cur, E5_BETWEEN, f"{int(dt)} s, {pat}")
    text += table(rows, "Contrast")
    out = R / "analysis"
    out.mkdir(exist_ok=True)
    (out / "report-e5.md").write_text("\n".join(text) + "\n")
    pd.DataFrame(rows).to_csv(out / "report-e5.csv", index=False)
    means.to_csv(out / "report-e5-means.csv")
    print("\n".join(text))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", required=True)
    ap.add_argument("--what", required=True, choices=["e1", "e5"])
    a = ap.parse_args()
    np.seterr(all="ignore")
    (e1 if a.what == "e1" else e5)(a.city)


if __name__ == "__main__":
    main()
