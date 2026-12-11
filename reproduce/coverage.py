"""Reference coverage (Table tab:coverage, Porto rows, and Threats, "Reference coverage").

A selected trip is resolvable (R) when its dense-GPS reference is one connected route, which is
exactly when the matchers were run and scored on it; otherwise it is unresolvable (U). From the
cohort lists and the main runs this script computes, per cohort:

- U, n (%) among the 15,000 selected trips;
- share of trips with a GPS gap above 300 s, R / U (cohort column flag_gap300);
- Delta_U*: the mean contrast on unresolvable trips that would make the cohort contrast of
  HMM-Select minus HMM-Shortest zero, -r * Delta_C / (1 - r), with r the resolvable fraction and
  Delta_C the unrounded six-interval contrast on resolvable trips.

Path length (km) and "No cand." need the dense-GPS references and the road graph
(data/pgt/..., data/porto/porto_drive.pkl), which are rebuilt by the full pipeline (reproduce/Makefile)
and are not part of the per-trip bundle; they are not recomputed here.

    uv run python reproduce/coverage.py

Writes reproduce/out/coverage.csv and exits 1 if a number differs from the paper
(reproduce/expected/coverage.csv).
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from common import cohort, load_runs, out
from e1_e2 import check, script

h1 = script("h1v2_report")


def main() -> None:
    np.seterr(all="ignore")
    run = load_runs(["confirm/tn12"])
    run = run[run.method.isin(["T-SP", "L1"])]
    got, rows = {}, []
    for v, name in (("all", "all"), ("ge5", "long")):
        man = cohort(v)
        sub = run[run.trip_id.isin(set(man.trip_id))]
        p6 = h1.per_trip(sub).dropna(subset=["T-SP", "L1"])
        res = man.trip_id.isin(set(p6.index))
        n, n_u = len(man), int((~res).sum())
        r = 1 - n_u / n
        delta_c = float((p6["L1"] - p6["T-SP"]).mean())
        gap = man.flag_gap300.astype(bool)
        row = dict(
            cohort=name,
            selected=n,
            resolvable=n - n_u,
            unresolvable=n_u,
            u_pct=100 * n_u / n,
            gap300_pct_r=100 * gap[res].mean(),
            gap300_pct_u=100 * gap[~res].mean(),
            delta_c=delta_c,
            delta_u_star=-r * delta_c / (1 - r),
        )
        rows.append(row)
        for k in ("unresolvable", "u_pct", "gap300_pct_r", "gap300_pct_u", "delta_u_star"):
            got[f"coverage.{name}.{k}"] = row[k]
    tab = pd.DataFrame(rows)
    tab.to_csv(out("coverage.csv"), index=False)
    print(tab.round(4).to_string(index=False))
    sys.exit(1 if check("coverage", got) else 0)


if __name__ == "__main__":
    main()
