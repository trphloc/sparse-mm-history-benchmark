"""Main analysis (H1-v2 in the code): six-level primary contrasts plus the declared secondaries.

Primary: per-trip length-F averaged with equal weight over the six levels
30-300 s, on the selected manifest trips whose pseudo reference is unbroken; paired contrasts
with a trip bootstrap (10,000 resamples, seed 0). Coverage: every selected trip is counted;
trips with a broken or missing reference are reported as ``unknown`` (intention to evaluate).

Secondary: mean without 30 s; each level; without trips flagged for a GPS gap > 300 s or an
implied speed > 200 km/h; vehicle-day cluster bootstrap of the primary contrasts; strata by
points kept at 300 s; share of broken method routes per level.

    uv run python scripts/h1v2_report.py --run runs/h1v2-porto/confirm/tn12 \
        --pgt data/pgt/<test pgt>.parquet --manifest data/h1v2/<manifest>.csv --top 5000 \
        --name "Porto test" --out runs/h1v2-porto/analysis/report.md
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

LEVELS = (30, 60, 120, 180, 240, 300)
PRIMARY = [("L1", "T-SP"), ("L1", "FP-M"), ("L3", "L2")]
DESCRIPTIVE = [("L2", "T-SP"), ("L3", "T-SP"), ("L1", "EFM-OLD"), ("FP-M", "T-SP")]
# Amendment 01: STMATCH, descriptive; skipped when the run has no ST-M rows.
STM = [("L1", "ST-M"), ("ST-M", "T-SP")]
# Amendment 02: FMM, only at the levels its UBODT covers (Porto 30-60 s);
# its contrasts use the mean over those levels, and it is left out of the six-level means.
FMM = [("L1", "FMM"), ("FMM", "T-SP"), ("ST-M", "FMM")]
# Amendment 03: HTMM re-implementation, read like C2; skipped when the run has no HTMM rows.
HTMM = [("L1", "HTMM"), ("HTMM", "T-SP"), ("HTMM", "ST-M"), ("HTMM", "FP-M")]
DELTA = 0.01
N_BOOT, SEED = 10_000, 0


def level_name(v: int) -> str:
    return f"dt={float(v)}"


def boot_mean(d: np.ndarray, n: int = N_BOOT, seed: int = SEED) -> tuple[float, float, float]:
    """Mean and 95% percentile CI, resampling rows (trips)."""
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def boot_cluster(
    d: np.ndarray, cluster: np.ndarray, n: int = N_BOOT, seed: int = SEED
) -> tuple[float, float, float]:
    """Mean over trips and 95% CI, resampling whole clusters (vehicle-days)."""
    codes, inv = np.unique(cluster, return_inverse=True)
    s = np.bincount(inv, weights=d, minlength=len(codes))
    c = np.bincount(inv, minlength=len(codes)).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(codes), (n, len(codes)))
    m = s[idx].sum(1) / c[idx].sum(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def per_trip(df: pd.DataFrame, levels=LEVELS) -> pd.DataFrame:
    """Per-trip mean F over ``levels`` (method columns); trips missing a level are dropped."""
    sub = df[df.level.isin([level_name(v) for v in levels])]
    w = sub.pivot_table(index=["trip_id", "level"], columns="method", values="f")
    cnt = w.groupby("trip_id").size()
    full = cnt.index[cnt == len(levels)]
    return w.groupby("trip_id").mean().loc[full]


def contrast_rows(per: pd.DataFrame, pairs, label: str, cluster=None) -> list[dict]:
    rows = []
    for a, b in pairs:
        if a not in per or b not in per:
            continue
        d = (per[a] - per[b]).dropna()
        if d.empty:
            continue
        if cluster is not None:
            est, lo, hi = boot_cluster(d.to_numpy(), cluster.loc[d.index].to_numpy())
        else:
            est, lo, hi = boot_mean(d.to_numpy())
        rows.append(dict(set=label, contrast=f"{a} − {b}", n=len(d), est=est, lo=lo, hi=hi))
    return rows


def coverage(man: pd.DataFrame, pgt: pd.DataFrame) -> dict:
    sel = set(man.trip_id)
    seg = pgt.set_index("trip_id").n_segments
    ok = {t for t in sel if t in seg.index and seg[t] == 1}
    broken = {t for t in sel if t in seg.index and seg[t] > 1}
    return dict(
        selected=len(sel),
        resolvable=len(ok),
        unknown_broken=len(broken),
        unknown_missing=len(sel) - len(ok) - len(broken),
    )


def analyse(run: pd.DataFrame, man: pd.DataFrame, pgt: pd.DataFrame) -> dict:
    run = run.rename(columns={"len_f": "f"})
    run = run[run.trip_id.isin(set(man.trip_id))]
    mi = man.set_index("trip_id")
    out: dict = dict(coverage=coverage(man, pgt))
    fmm_levels = tuple(v for v in LEVELS if level_name(v) in set(run[run.method == "FMM"].level))
    run6 = run[run.method != "FMM"]
    p6 = per_trip(run6)
    out["n_scored"] = len(p6)
    out["means6"] = p6.mean().to_dict()
    rows = contrast_rows(p6, PRIMARY + DESCRIPTIVE + STM + HTMM, "6 levels (primary)")
    if fmm_levels:
        pf = per_trip(run, fmm_levels).loc[lambda x: x.index.isin(p6.index)]
        lab = "/".join(str(v) for v in fmm_levels)
        rows += contrast_rows(pf, FMM, f"FMM levels ({lab} s)")
        out["means_fmm_levels"] = pf.mean().to_dict()
    rows += contrast_rows(p6, PRIMARY, "6 levels, vehicle-day cluster bootstrap", mi.vehicle_day)
    rows += contrast_rows(per_trip(run, LEVELS[1:]), PRIMARY, "5 levels, without 30 s")
    flagged = mi.index[mi.flag_gap300.astype(bool) | mi.flag_jump200.astype(bool)]
    rows += contrast_rows(p6.drop(index=flagged, errors="ignore"), PRIMARY, "without GPS-flagged trips")
    for v in LEVELS:
        pv = per_trip(run, (v,)).loc[lambda x, i=p6.index: x.index.isin(i)]
        rows += contrast_rows(pv, PRIMARY + STM + FMM + HTMM, f"{v} s")
    kmin = mi.loc[p6.index, [f"kept_dt{v}" for v in LEVELS]].min(axis=1)
    if kmin.min() < 5:  # cohort "all": strata by points kept
        for k in (3, 5):
            rows += contrast_rows(p6[(kmin >= k).to_numpy()], PRIMARY, f">= {k} points at all 6 levels")
    k300 = mi.loc[p6.index, "kept_dt300"]
    for lab, m in [
        ("300 s keeps 2 points", k300 == 2),
        ("300 s keeps 3-4", k300.between(3, 4)),
        ("300 s keeps 5", k300 == 5),
        ("300 s keeps 6-7", k300.between(6, 7)),
        ("300 s keeps >= 8", k300 >= 8),
    ]:
        rows += contrast_rows(p6[m.to_numpy()], PRIMARY, lab)
    out["contrasts"] = pd.DataFrame(rows)
    if "n_segments" in run:
        br = run.assign(broken=run.n_segments > 1).pivot_table(
            index="method", columns="level", values="broken"
        )
        out["broken"] = br[[level_name(v) for v in LEVELS if level_name(v) in br]]
    return out


def markdown(res: dict, name: str) -> str:
    c = res["coverage"]
    lines = [
        f"# H1-v2 — {name}",
        "",
        f"Selected {c['selected']} trips; usable reference {c['resolvable']}; "
        f"unknown (broken reference) {c['unknown_broken']}; unknown (missing) "
        f"{c['unknown_missing']}. Scored at all 6 levels: {res['n_scored']}.",
        "",
        "Mean F over 6 levels: "
        + ", ".join(f"{k} {v:.4f}" for k, v in sorted(res["means6"].items())),
        "",
    ]
    if "means_fmm_levels" in res:
        lines += [
            "Mean F over the FMM levels: "
            + ", ".join(f"{k} {v:.4f}" for k, v in sorted(res["means_fmm_levels"].items())),
            "",
        ]
    lines += [
        f"| Set | Contrast | n | Estimate [95% CI] | >= delta={DELTA} and lower bound > 0 |",
        "|---|---|---|---|---|",
    ]
    for r in res["contrasts"].itertuples():
        meets = "yes" if r.est >= DELTA and r.lo > 0 else "no"
        lines.append(
            f"| {r.set} | {r.contrast} | {r.n} "
            f"| {r.est:+.4f} [{r.lo:+.4f}; {r.hi:+.4f}] | {meets} |"
        )
    if "broken" in res:
        lines += ["", "Share of broken routes per method and level:", ""]
        lines.append(res["broken"].to_markdown(floatfmt=".3f"))
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run folder with trips.parquet")
    ap.add_argument("--pgt", required=True, help="pseudo-GT parquet of the selected trips")
    ap.add_argument("--manifest", required=True)
    ap.add_argument(
        "--extra-run", action="append", default=[], help="run folder merged in (ST-M, FMM, HTMM)"
    )
    ap.add_argument("--top", type=int, default=0)
    ap.add_argument("--name", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    man = pd.read_csv(a.manifest)
    if a.top:
        man = man[man["rank"] < a.top]
    run = pd.read_parquet(f"{a.run}/trips.parquet")
    for extra in a.extra_run:
        ex = pd.read_parquet(f"{extra}/trips.parquet")
        run = pd.concat([run, ex[~ex.method.isin(set(run.method))]], ignore_index=True)
    pgt = pd.read_parquet(a.pgt, columns=["trip_id", "n_segments"])
    res = analyse(run, man, pgt)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(markdown(res, a.name))
    res["contrasts"].to_csv(Path(a.out).with_suffix(".csv"), index=False)
    print(Path(a.out).read_text())


if __name__ == "__main__":
    main()
