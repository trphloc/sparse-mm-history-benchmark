"""Summarize an H1-v2 cost run (scripts/time_methods.py on the scripts/h1v2_cost_sample.py order) into runs/h1v2-cost/<city>/n<N>/report.md.

Per pass (cold, warm, lat1), method and level: median, p95 (with a trip bootstrap 95% CI, 1,000
replicates, seed 0) and mean seconds per trip-level. Per call: wall clock, throughput (trip-levels
per second), cgroup memory.peak and setup time. Quality is joined, not recomputed: mean length F of
the same sample trips from the archived main runs (runs/h1v2-<city>/confirm/{tn12,stm,fmm,htmm}).

    uv run python scripts/h1v2_cost_report.py --city porto --n 500
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def boot_q(x: np.ndarray, q: float, reps: int = 1000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    b = np.quantile(x[rng.integers(0, len(x), (reps, len(x)))], q, axis=1)
    return float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", required=True)
    ap.add_argument("--n", type=int, required=True)
    a = ap.parse_args()
    out = Path(f"runs/h1v2-cost/{a.city}/n{a.n}")
    rows, calls = [], []
    for js in sorted(out.glob("*.json")):
        pq = js.with_suffix(".parquet")
        if not pq.is_file():
            continue
        m = json.loads(js.read_text())
        pas = js.stem.split("-", 1)[0]
        df = pd.read_parquet(pq)
        calls.append(
            dict(
                call=js.stem,
                workers=m["workers"],
                trips=m["n_trips"],
                jobs=m["jobs"],
                wall_s=m["wall_sec"],
                jobs_per_s=m["jobs"] / m["wall_sec"],
                peak_mib=m["memory_peak_mb"],
                setup_s=m["setup_sec"],
                ext_load="; ".join(m["ext_load"]),
            )
        )
        for (lv, meth), g in df.groupby(["level", "method"]):
            s = g.sec.to_numpy()
            lo, hi = boot_q(s, 0.95)
            rows.append(
                dict(
                    pass_=pas,
                    method=meth,
                    level=lv,
                    n=len(s),
                    p50=np.median(s),
                    p95=np.quantile(s, 0.95),
                    p95_lo=lo,
                    p95_hi=hi,
                    mean=s.mean(),
                    hist_share=g.hist_query_sec.sum() / max(s.sum(), 1e-12),
                )
            )
    lat = pd.DataFrame(rows)
    lat["lv"] = lat.level.str.split("=").str[1].astype(float)
    lat = lat.sort_values(["pass_", "method", "lv"]).drop(columns="lv")
    sample = pd.read_csv(f"data/h1v2/{a.city}-cost-sample.csv", dtype={"trip_id": str}).head(a.n)
    ids = set(sample.trip_id)
    qual = []
    for r in ["tn12", "stm", "fmm", "htmm"]:
        f = Path(f"runs/h1v2-{a.city}/confirm/{r}/trips.parquet")
        if f.is_file():
            t = pd.read_parquet(f, columns=["method", "level", "trip_id", "len_f"])
            t = t[t.trip_id.astype(str).isin(ids) & (t.method != "T-K")]
            if r == "htmm":  # that run also carries T-SP, already taken from tn12
                t = t[t.method == "HTMM"]
            qual.append(t.groupby("method").len_f.mean())
    q = pd.concat(qual).rename("mean_len_f").to_frame() if qual else pd.DataFrame()
    text = [
        f"# Cost, {a.city}, {a.n} trips (seeded random sample)",
        "",
        "Seconds per trip-level; p95 with a trip bootstrap CI (1,000 resamples, seed 0). "
        "cold: new Router and history cache per trip-level; warm: caches kept per process; "
        "lat1: 1 process, cold, first 100 trips of the sample.",
        "",
        "## Per call (throughput, memory)",
        "",
        pd.DataFrame(calls).to_markdown(index=False, floatfmt=".2f"),
        "",
        "## Latency per level",
        "",
        lat.to_markdown(index=False, floatfmt=".3f"),
        "",
        "## Quality of the same trips (from the main runs, mean over available levels)",
        "",
        q.to_markdown(floatfmt=".4f") if len(q) else "(none)",
    ]
    (out / "report.md").write_text("\n".join(text) + "\n")
    lat.to_csv(out / "latency.csv", index=False)
    print("\n".join(text))


if __name__ == "__main__":
    main()
