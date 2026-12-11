"""Parse an OSM XML file into a pickled RoadGraph and print basic stats.

    HMM_DATASET=porto uv run python scripts/build_graph.py data/porto/porto.osm \
        data/porto/porto_drive.pkl
"""

import argparse
import hashlib
import os
import pickle
import time
from pathlib import Path

from hmm_hist.datasets import get as get_dataset
from hmm_hist.osm import load_osm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("osm")
    ap.add_argument("out")
    ap.add_argument("--legacy", action="store_true")
    ap.add_argument("--crs", default=None, help="default: CRS of HMM_DATASET (datasets.py)")
    a = ap.parse_args()
    t0 = time.time()
    crs = a.crs or get_dataset().crs
    g = load_osm(Path(a.osm).expanduser(), legacy=a.legacy, crs=crs)
    sha = hashlib.sha256(Path(a.osm).expanduser().read_bytes()).hexdigest()
    g.meta = {"osm": str(a.osm), "osm_sha256": sha, "legacy": a.legacy, "crs": crs}
    with open(a.out + ".tmp", "wb") as f:
        pickle.dump(g, f)
    os.replace(a.out + ".tmp", a.out)  # file appears only when complete
    print(
        f"nodes={g.n_nodes} edges={g.n_edges} total_km={g.edge_len.sum() / 1000:.0f} "
        f"median_edge_m={float(sorted(g.edge_len)[g.n_edges // 2]):.1f} sec={time.time() - t0:.0f}"
    )
    print("sha256", sha)


if __name__ == "__main__":
    main()
