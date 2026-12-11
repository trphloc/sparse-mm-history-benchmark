"""Convert the Porto taxi data (UCI 339, ECML/PKDD 2015, CC BY 4.0) to a trips parquet.

Input: ``train.csv`` (or the ``train.csv.zip`` from UCI) with TRIP_ID, TAXI_ID, TIMESTAMP (Unix
seconds, trip start), MISSING_DATA and POLYLINE ([[lon, lat], ...], one point every 15 s).
Output: a trips parquet with columns (trip_id, taxi_id, start, end, n, x, y, t), the format the
pipeline reads.

Rules (fixed before any matching):
* keep trips that start in [history start, test end) of the porto settings (Europe/Lisbon time);
* drop MISSING_DATA=True, empty polylines, and trips with any point outside the dataset bbox;
* point i is at TIMESTAMP + 15 i s; consecutive duplicate points are dropped (the first is
  kept), as for the other domain of the paper, so a parked taxi does not add points.

* TRIP_ID is not unique in the source (a few dozen ids occur twice with different polylines);
  every trip whose id occurs more than once among the kept trips is dropped, so trip_id is a
  key for the rest of the pipeline.

Trips with < 5 points are kept here and dropped by build_pseudo_gt.py.

    HMM_DATASET=porto uv run python scripts/convert_porto.py data/porto/train.csv.zip \
        data/porto/trips.parquet
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pyproj import Transformer

from hmm_hist.datasets import get as get_dataset

DT = 15.0  # seconds between Porto points
TZ = "Europe/Lisbon"


def convert_chunk(df: pd.DataFrame, ds, tr: Transformer, counts: dict) -> dict:
    lon0, lat0, lon1, lat1 = ds.bbox
    start = pd.to_datetime(df.TIMESTAMP, unit="s", utc=True).dt.tz_convert(TZ).dt.tz_localize(None)
    keep = (start >= ds.history[0]) & (start < ds.test[1])
    counts["outside_months"] += int((~keep).sum())
    miss = df.MISSING_DATA.astype(str).str.lower().eq("true")
    counts["missing_data"] += int((keep & miss).sum())
    keep &= ~miss
    cols = {k: [] for k in ("trip_id", "taxi_id", "start", "end", "n", "x", "y", "t")}
    for tid, taxi, st, poly in zip(
        df.TRIP_ID[keep], df.TAXI_ID[keep], start[keep], df.POLYLINE[keep], strict=True
    ):
        p = np.asarray(json.loads(poly), dtype=float).reshape(-1, 2)  # lon, lat
        if len(p) == 0:
            counts["empty"] += 1
            continue
        if (
            (p[:, 0] < lon0).any()
            or (p[:, 0] > lon1).any()
            or (p[:, 1] < lat0).any()
            or (p[:, 1] > lat1).any()
        ):
            counts["outside_bbox"] += 1
            continue
        t = np.arange(len(p)) * DT
        dup = np.zeros(len(p), bool)
        dup[1:] = (p[1:] == p[:-1]).all(axis=1)
        counts["duplicate_points"] += int(dup.sum())
        p, t = p[~dup], t[~dup]
        x, y = tr.transform(p[:, 1], p[:, 0])  # authority order (lat, lon)
        cols["trip_id"].append(int(tid))
        cols["taxi_id"].append(int(taxi))
        cols["start"].append(st.strftime("%Y-%m-%d %H:%M:%S"))
        end = st + pd.Timedelta(seconds=(len(dup) - 1) * DT)  # last original point
        cols["end"].append(end.strftime("%Y-%m-%d %H:%M:%S"))
        cols["n"].append(len(t))
        cols["x"].append(np.asarray(x))
        cols["y"].append(np.asarray(y))
        cols["t"].append(t)
        counts["kept"] += 1
    return cols


def drop_duplicate_ids(table: pa.Table) -> tuple[pa.Table, int]:
    """Drop every row whose trip_id occurs more than once; return (table, rows dropped)."""
    ids = table.column("trip_id").to_numpy()
    _, inv, cnt = np.unique(ids, return_inverse=True, return_counts=True)
    keep = cnt[inv] == 1
    return table.filter(pa.array(keep)), int((~keep).sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="train.csv or train.csv.zip")
    ap.add_argument("out")
    ap.add_argument("--chunksize", type=int, default=100_000)
    a = ap.parse_args()
    ds = get_dataset("porto")
    tr = Transformer.from_crs("EPSG:4326", ds.crs)
    counts = dict(
        rows=0, outside_months=0, missing_data=0, empty=0, outside_bbox=0, duplicate_points=0,
        kept=0,
    )  # fmt: skip
    t0 = time.time()
    tables = []
    reader = pd.read_csv(
        a.src,
        usecols=["TRIP_ID", "TAXI_ID", "TIMESTAMP", "MISSING_DATA", "POLYLINE"],
        dtype={"TRIP_ID": "int64", "TAXI_ID": "int64", "TIMESTAMP": "int64", "POLYLINE": str},
        chunksize=a.chunksize,
    )
    for chunk in reader:
        counts["rows"] += len(chunk)
        cols = convert_chunk(chunk, ds, tr, counts)
        if cols["trip_id"]:
            tables.append(pa.table(cols))
        took = time.time() - t0
        print(f"{counts['rows']} rows, kept {counts['kept']} ({took:.0f} s)", flush=True)
    table, ndup = drop_duplicate_ids(pa.concat_tables(tables))
    table = table.sort_by("trip_id")
    counts["duplicate_trip_id"] = ndup
    counts["kept"] -= ndup
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, a.out + ".tmp")
    os.replace(a.out + ".tmp", a.out)
    counts.update(dataset=ds.name, bbox=ds.bbox, months=[ds.history[0], ds.test[1]], tz=TZ)
    Path(a.out).with_suffix(".json").write_text(json.dumps(counts, indent=1))
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
