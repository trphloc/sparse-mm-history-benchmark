"""Compare the built road graph and trip table with checksums/counts.json.

Their sha256 can change with pickle / pyarrow versions; these counts should not.

    uv run python reproduce/check_counts.py
"""

import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

from hmm_hist.realdata import load_graph

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "porto"


def main() -> None:
    want = json.loads((ROOT / "checksums" / "counts.json").read_text())
    g = load_graph(str(D / "porto_drive.pkl"))
    conv = json.loads((D / "trips.json").read_text())
    got = {
        "graph nodes": (g.n_nodes, want["porto_drive.pkl"]["nodes"]),
        "graph directed edges": (len(g.edge_u), want["porto_drive.pkl"]["directed_edges"]),
        "graph crs": (str(g.crs), want["porto_drive.pkl"]["crs"]),
        "trips: input rows": (conv["rows"], want["trips.parquet"]["rows"]),
        "trips: kept": (pq.ParquetFile(D / "trips.parquet").metadata.num_rows, want["trips.parquet"]["kept"]),
        "trips: duplicate trip ids": (conv["duplicate_trip_id"], want["trips.parquet"]["duplicate_trip_id"]),
    }
    bad = 0
    for k, (a, b) in got.items():
        print(f"{'ok  ' if a == b else 'DIFF'} {k}: {a}" + ("" if a == b else f" (expected {b})"))
        bad += a != b
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
