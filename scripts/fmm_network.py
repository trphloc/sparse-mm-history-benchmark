"""Export a RoadGraph for the FMM library and build its UBODT (baselines FMM / ST-M).

Run inside the Docker image (docker/fmm/Dockerfile), from the repo mounted at /work:

    docker run --rm -v "$PWD":/work -e HMM_DATASET=porto hmm-hist-fmm \
        python scripts/fmm_network.py --graph data/porto/porto_drive.pkl --delta 1000

Writes to ``data/fmm/<dataset>/`` (or ``--out``):

* ``edges.shp``: one straight line per edge of the graph, fields ``id`` (= this repo's edge
  id), ``source``, ``target`` (node ids). Map unit = metres of the graph's projected CRS.
* ``ubodt_<delta>.bin`` + ``ubodt.json``: the upper-bounded origin-destination table of FMM
  for shortest paths up to ``delta`` metres, with build time and size.

``--count-only``: build the UBODT for ``--delta`` and report rows/size/time without keeping
the default pointer (used to measure how large ``delta`` can be before choosing).
"""

import argparse
import csv
import json
import os
import subprocess
import time
from pathlib import Path

from hmm_hist.realdata import load_graph


def export_edges(g, out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "edges.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "source", "target", "WKT"])
        for e in range(g.n_edges):
            u, v = int(g.edge_u[e]), int(g.edge_v[e])
            (x0, y0), (x1, y1) = g.node_xy[u], g.node_xy[v]
            w.writerow([e, u, v, f"LINESTRING({x0:.3f} {y0:.3f},{x1:.3f} {y1:.3f})"])
    shp = out / "edges.shp"
    for p in out.glob("edges.*"):
        if p.suffix != ".csv":
            p.unlink()
    subprocess.run(
        ["ogr2ogr", "-f", "ESRI Shapefile", str(shp), str(csv_path),
         "-oo", "GEOM_POSSIBLE_NAMES=WKT", "-oo", "KEEP_GEOM_COLUMNS=NO",
         "-oo", "AUTODETECT_TYPE=YES", "-nlt", "LINESTRING"],
        check=True,
    )  # fmt: skip
    csv_path.unlink()
    return shp


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True)
    ap.add_argument("--delta", type=float, required=True, help="UBODT bound (m)")
    ap.add_argument("--out", default="")
    ap.add_argument("--count-only", action="store_true")
    a = ap.parse_args()
    import fmm

    out = Path(a.out) if a.out else Path("data/fmm") / os.environ.get("HMM_DATASET", "porto")
    g = load_graph(a.graph)
    shp = out / "edges.shp"
    if not shp.exists():
        export_edges(g, out)
    network = fmm.Network(str(shp), "id", "source", "target")
    graph = fmm.NetworkGraph(network)
    name = f"ubodt_{int(a.delta)}.bin"
    t0 = time.time()
    fmm.UBODTGenAlgorithm(network, graph).generate_ubodt(str(out / name), a.delta, True, True)
    sec = time.time() - t0
    size = (out / name).stat().st_size
    info = dict(file=name, delta=a.delta, build_sec=round(sec, 1), bytes=size,
                edges=network.get_edge_count(), nodes=network.get_node_count())  # fmt: skip
    print(json.dumps(info))
    if not a.count_only:
        (out / "ubodt.json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
