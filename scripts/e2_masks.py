"""E2 masks (called E5 in the code and file names): same number of real points, different dropout shape.

For each trip and density dt in {60, 120, 180} s, n = points kept by the H1-v2 interval thinning
at dt. Every mask keeps exactly n real points, always the first and the last, no interpolation:
  uniform  n - 2 targets evenly spaced between first and last, each jittered up to +-25% of a step
  random   n - 2 interior points drawn uniformly without replacement
  block1   one contiguous time block of 40% of the duration removed (start in [5%, 55%]),
           n - 2 points near evenly spaced over the remaining time
  block3   three non-overlapping blocks of 40%/3 each (inside [2%, 98%]), the rest as block1
Three reps per (trip, pattern, dt), seeded by (seed, trip id, pattern, dt, rep). A mask that
cannot keep n distinct real points is dropped and counted. mask_id = (pattern*3 + dt_i)*3 + rep.

    HMM_DATASET=porto python scripts/e2_masks.py --pgt <test pgt> --trips <trips> \
        --manifest data/h1v2/porto-test-manifest-ge5.csv --top 15000 --n 2000 \
        --sample-out data/h1v2/porto-e5-sample.csv \
        --out data/h1v2/porto-e5-masks.parquet
    (dev smoke: --pgt <dev pgt> --part B --n 50, no --manifest)
"""

import argparse
import json
import zlib

import numpy as np
import pandas as pd

from hmm_hist.data import Trip, sparsify_interval
from hmm_hist.realdata import load_dev

PATTERNS = ["uniform", "random", "block1", "block3"]
DTS = [60.0, 120.0, 180.0]
REPS = 3
BLOCK_SHARE = 0.4


def mask_id(p: int, d: int, r: int) -> int:
    return (p * len(DTS) + d) * REPS + r


def _pick(t: np.ndarray, targets: np.ndarray, allowed: np.ndarray, k: int) -> list[int] | None:
    """k distinct allowed interior indices, each the nearest unused one to its target."""
    cand = np.flatnonzero(allowed)
    if len(cand) < k:
        return None
    used: set[int] = set()
    for x in targets:
        order = cand[np.argsort(np.abs(t[cand] - x), kind="stable")]
        for i in order:
            if int(i) not in used:
                used.add(int(i))
                break
    return sorted(used) if len(used) == k else None


def _even_over(t0: float, t1: float, blocks: list[tuple[float, float]], k: int) -> np.ndarray:
    """k targets evenly spaced over [t0, t1] minus the blocks (measured in kept time)."""
    segs, a = [], t0
    for b0, b1 in sorted(blocks):
        segs.append((a, b0))
        a = b1
    segs.append((a, t1))
    lens = np.array([s1 - s0 for s0, s1 in segs])
    total = lens.sum()
    out = []
    for j in range(1, k + 1):
        u = j * total / (k + 1)
        for (s0, _), ln in zip(segs, lens, strict=True):
            if u <= ln:
                out.append(s0 + u)
                break
            u -= ln
        else:
            out.append(segs[-1][1])
    return np.array(out)


def make_mask(t: np.ndarray, n: int, pattern: str, rng: np.random.Generator) -> list[int] | None:
    last = len(t) - 1
    k = n - 2
    interior = np.zeros(len(t), bool)
    interior[1:last] = True
    if k <= 0:
        return [0, last]
    t0, t1 = float(t[0]), float(t[last])
    dur = t1 - t0
    if pattern == "uniform":
        step = dur / (n - 1)
        targets = t0 + step * (np.arange(1, n - 1) + rng.uniform(-0.25, 0.25, k))
        mid = _pick(t, targets, interior, k)
    elif pattern == "random":
        cand = np.flatnonzero(interior)
        mid = sorted(rng.choice(cand, k, replace=False).tolist()) if len(cand) >= k else None
    else:
        nb = 1 if pattern == "block1" else 3
        ln = BLOCK_SHARE * dur / nb
        if nb == 1:
            s = t0 + rng.uniform(0.05, 0.55) * dur
            blocks = [(s, s + ln)]
        else:
            for _ in range(1000):
                ss = np.sort(t0 + rng.uniform(0.02 * dur, 0.98 * dur - ln, nb))
                if np.all(np.diff(ss) >= ln):
                    break
            else:
                return None
            blocks = [(float(s), float(s) + ln) for s in ss]
        allowed = interior.copy()
        for b0, b1 in blocks:
            allowed &= ~((t >= b0) & (t <= b1))
        mid = _pick(t, _even_over(t0, t1, blocks, k), allowed, k)
    if mid is None:
        return None
    return [0, *mid, last]


def masks_for(trip: Trip, seed: int) -> list[dict]:
    t = np.asarray(trip.t, float)
    tid = zlib.crc32(str(trip.trip_id).encode())
    rows = []
    for d, dt in enumerate(DTS):
        n = len(sparsify_interval(trip, dt))
        for p, pat in enumerate(PATTERNS):
            for r in range(REPS):
                rng = np.random.default_rng([seed, tid, p, int(dt), r])
                keep = make_mask(t, n, pat, rng)
                rows.append(
                    dict(
                        trip_id=trip.trip_id,
                        mask_id=mask_id(p, d, r),
                        pattern=pat,
                        dt=dt,
                        rep=r,
                        n=n,
                        ok=keep is not None,
                        keep=keep or [],
                        max_gap=float(np.max(np.diff(t[keep]))) if keep else np.nan,
                    )
                )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pgt", required=True)
    ap.add_argument("--trips", required=True)
    ap.add_argument("--manifest", default="", help="H1-v2 cohort manifest CSV (trip_id, rank)")
    ap.add_argument("--top", type=int, default=15000)
    ap.add_argument("--part", default="all", choices=["A", "B", "all"])
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261125)
    ap.add_argument("--prereg", default="", help="protocol file to hash (optional)")
    ap.add_argument("--sample-out", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.manifest:  # the cohort is from the test month
        from hmm_hist.data import unlock_test

        unlock_test(a.prereg or None)
    ids = None
    if a.manifest:
        m = pd.read_csv(a.manifest)
        ids = m[m["rank"] < a.top].trip_id
    if a.manifest:
        trips = load_dev(a.pgt, a.trips, "all", 0, ids)  # scorable cohort trips, by trip id
        order = np.random.default_rng(a.seed).permutation(len(trips))[: a.n]
        trips = [trips[i] for i in sorted(order)]
    else:
        trips = load_dev(a.pgt, a.trips, a.part, a.n)
    rows = [r for tr in trips for r in masks_for(tr, a.seed)]
    df = pd.DataFrame(rows)
    df.to_parquet(a.out)
    if a.sample_out:
        pd.DataFrame({"trip_id": [t.trip_id for t in trips]}).to_csv(a.sample_out, index=False)
    summary = dict(
        trips=len(trips),
        masks=len(df),
        dropped=int((~df.ok).sum()),
        dropped_by=df[~df.ok].groupby(["pattern", "dt"]).size().to_dict() if (~df.ok).any() else {},
        n_median=df.groupby("dt").n.median().to_dict(),
        max_gap_median=df[df.ok].groupby(["pattern", "dt"]).max_gap.median().round(1).to_dict(),
    )
    summary = {
        k: (
            {
                "/".join(map(str, kk)) if isinstance(kk, tuple) else str(kk): vv
                for kk, vv in v.items()
            }
            if isinstance(v, dict)
            else v
        )
        for k, v in summary.items()
    }
    with open(a.out.replace(".parquet", ".json"), "w") as f:
        json.dump(
            vars(a) | {"summary": {str(k): v for k, v in summary.items()}}, f, indent=1, default=str
        )
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
