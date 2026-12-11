"""Per-dataset settings: projection, month splits, file locations, test lock.

The dataset is chosen with the environment variable ``HMM_DATASET`` (default ``porto``), so
every script and the test lock agree without extra arguments. This public release contains the
Porto settings only; the Domain A data of the paper cannot be released.

    uv run python -m hmm_hist.datasets --shell        # prints shell variables
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Dataset:
    name: str
    crs: str  # metric projection of the GPS points and the road graph
    history: tuple[str, str]  # [start, end) of trip start times
    dev: tuple[str, str]
    test: tuple[str, str]  # locked: read only with HMM_HIST_CONFIRM=1 (see data.unlock_test)
    graph: str  # pickled drivable RoadGraph
    trips: str  # trips parquet with exact per-point times (column t)
    osm: str  # OSM XML the graph is built from
    times: str  # how per-point times were obtained (written to pgt metadata)
    bbox: tuple[float, float, float, float] | None = None  # lon_min, lat_min, lon_max, lat_max

    def months(self, split: str) -> str:
        """File-name label of a split, e.g. ``2014-01_2014-04`` or ``2014-05``."""
        a, b = getattr(self, split)
        first = pd.Timestamp(a).strftime("%Y-%m")
        last = (pd.Timestamp(b) - pd.Timedelta(days=1)).strftime("%Y-%m")
        return first if first == last else f"{first}_{last}"


DATASETS = {
    "porto": Dataset(
        name="porto",
        crs="EPSG:32629",  # WGS 84 / UTM 29N
        history=("2014-01-01", "2014-05-01"),
        dev=("2014-05-01", "2014-06-01"),
        test=("2014-06-01", "2014-07-01"),
        graph="data/porto/porto_drive.pkl",
        trips="data/porto/trips.parquet",
        osm="data/porto/porto.osm",
        times="exact (Porto: start + 15 s per point)",
        bbox=(-8.80, 41.00, -8.45, 41.35),
    ),
}


def get(name: str | None = None) -> Dataset:
    name = name or os.environ.get("HMM_DATASET", "porto")
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; known: {sorted(DATASETS)}")
    return DATASETS[name]


def shell_vars(ds: Dataset) -> str:
    v = dict(
        DS_CRS=ds.crs,
        DS_GRAPH=ds.graph,
        DS_TRIPS=ds.trips,
        DS_OSM=ds.osm,
        HIST_START=ds.history[0],
        HIST_END=ds.history[1],
        HIST_LABEL=ds.months("history"),
        DEV_START=ds.dev[0],
        DEV_END=ds.dev[1],
        DEV_LABEL=ds.months("dev"),
        TEST_START=ds.test[0],
        TEST_END=ds.test[1],
        TEST_LABEL=ds.months("test"),
    )
    return "\n".join(f"{k}={val!r}" for k, val in v.items())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--shell", action="store_true")
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    print(shell_vars(get(a.name)) if a.shell else get(a.name))
