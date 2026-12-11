"""Run tuned methods on real taxi trips (dev split; with --test, the locked test month).

History = pseudo-GT pieces of history-month trips; reference = pseudo-GT of unbroken dev
trips. Sparsity by index (keep 1 in d points; Porto fixes are 15 s apart).

    HMM_DATASET=porto uv run python scripts/run_real.py --out runs/dev-b --part B --dev-n 500 \
        --configs configs/porto/hmm.json --dt 30,60,120,180,240,300 \
        --hist-pattern "data/pgt/porto-trips-x800-hist-2014-01_2014-04-s0-dt{v}.parquet"
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from hmm_hist import runner
from hmm_hist.data import unlock_test
from hmm_hist.matcher import config_from_dict, preset
from hmm_hist.realdata import load_dev, load_graph, load_histories, parse_levels
from hmm_hist.runner import run_experiment, summarize


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", default="data/porto/porto_drive.pkl")
    ap.add_argument("--trips", default="data/porto/trips.parquet")
    ap.add_argument("--hist", default="")
    ap.add_argument("--hist-frac", type=float, default=1.0)
    ap.add_argument("--hist-by", default="random", choices=["random", "recent"])
    ap.add_argument("--dev", default="data/pgt/porto-trips-x800-dev-2014-05-s2000.parquet")
    ap.add_argument("--test", action="store_true", help="confirmation run on the locked test split")
    ap.add_argument("--prereg", default="", help="protocol file to hash (optional)")
    ap.add_argument("--part", default="B", choices=["A", "B", "all"])
    ap.add_argument("--dev-n", type=int, default=500)
    ap.add_argument("--ids-from", default="", help="H1-v2 manifest CSV (trip_id, rank)")
    ap.add_argument("--top", type=int, default=0, help="with --ids-from: ranks < top only")
    ap.add_argument("--dmax", type=float, default=3000.0)
    ap.add_argument("--methods", default="T-SP,L0,L1,L2,L2tau,L3,Lalt")
    ap.add_argument("--configs", default="", help="JSON of tuned configs (overrides --methods)")
    ap.add_argument("--d", default="2,4,6,8,10")
    ap.add_argument("--dt", default="", help="levels in seconds, e.g. 30,60,120,300")
    ap.add_argument("--hist-pattern", default="", help="per-level history path with {v}")
    ap.add_argument(
        "--masks", default="", help="E2 masks parquet (scripts/e2_masks.py): levels = mask ids"
    )
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--save-routes",
        action="store_true",
        help="amendment 05: also store ordered predicted/reference edge ids in trips.parquet",
    )
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.save_routes:
        os.environ["HMM_SAVE_ROUTES"] = "1"  # read by runner.evaluate in the forked workers

    prereg_hash = unlock_test(a.prereg or None) if a.test else None
    pgt_meta_path = Path(a.dev).with_suffix(".json")
    pgt_meta = json.loads(pgt_meta_path.read_text()) if pgt_meta_path.is_file() else {}
    if a.test and pgt_meta.get("prereg_sha256") != prereg_hash:
        raise ValueError("test pseudo-GT was not built with this protocol file")

    g = load_graph(a.graph)
    levels = parse_levels(a.d, a.dt)
    mask_ids = None
    if a.masks:  # E2: one level per mask id, trips = the masked ones, one history for all
        mk = pd.read_parquet(a.masks)
        mk = mk[mk.ok]
        runner.MASKS.update(
            {(int(r.trip_id), int(r.mask_id)): list(r.keep) for r in mk.itertuples()}
        )
        levels = [("mk", float(i)) for i in sorted(mk.mask_id.unique())]
        mask_ids = sorted(mk.trip_id.unique())
    hist = load_histories(
        g, levels, a.hist, a.hist_pattern, a.dmax, frac=a.hist_frac, seed=a.seed, by=a.hist_by
    )
    ids = None
    if a.ids_from:
        m = pd.read_csv(a.ids_from)
        ids = (m[m["rank"] < a.top] if a.top else m).trip_id
    if mask_ids is not None:
        ids = mask_ids if ids is None else sorted(set(ids) & set(mask_ids))
    trips = load_dev(a.dev, a.trips, a.part, a.dev_n, ids)
    if a.configs:
        methods = [config_from_dict(c) for c in json.load(open(a.configs)).values()]
    else:
        methods = [preset(m) for m in a.methods.split(",")]
    exact = "t" in pq.ParquetFile(a.trips).schema_arrow.names
    config_hash = hashlib.sha256(Path(a.configs).read_bytes()).hexdigest() if a.configs else None
    cfg = vars(a) | {
        "dev_trips": len(trips),
        "times": "exact" if exact else "approximate",
        "prereg_sha256": prereg_hash,
        "configs_sha256": config_hash,
        "masks_sha256": hashlib.sha256(Path(a.masks).read_bytes()).hexdigest() if a.masks else None,
        "ids_from_sha256": hashlib.sha256(Path(a.ids_from).read_bytes()).hexdigest()
        if a.ids_from
        else None,
    }
    df_t, df_g = run_experiment(g, hist, trips, methods, levels, a.out, cfg, a.workers)
    trip, gaps = summarize(df_t, df_g)
    pd.set_option("display.width", 220)
    print(trip.to_string(index=False, float_format="%.3f"))
    print(gaps.pivot_table(index=["level", "method"], columns="stratum", values="gap_f").round(3))
    print(gaps.groupby(["level", "stratum"]).n.max().unstack())


if __name__ == "__main__":
    main()
