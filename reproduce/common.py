"""Shared paths and loaders for the Porto table scripts.

Every script here reads the per-trip outputs from the release bundle (extracted at the repository
root: runs/h1v2-porto/, data/h1v2/) and the cohort lists in data/porto/, and writes to reproduce/out/.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
# per-trip outputs: the release bundle by default; PORTO_RUNS=<folder> reads a rerun instead
RUNS = ROOT / os.environ.get("PORTO_RUNS", "runs/h1v2-porto")
DATA = ROOT / "data" / "porto"
OUT = ROOT / "reproduce" / "out"
LEVELS = (30, 60, 120, 180, 240, 300)
COHORTS = {"all": "cohort-all.csv", "ge5": "cohort-ge5.csv"}  # paper: All, Long


def script(name: str):
    """Import scripts/<name>.py as a module (scripts/ is not a package)."""
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cohort(v: str) -> pd.DataFrame:
    """Cohort list (15,000 selected trips, rank < 15000) with the manifest columns."""
    return pd.read_csv(DATA / COHORTS[v], dtype={"trip_id": str})


def load_runs(dirs: list[str], suffix: str = "") -> pd.DataFrame:
    """Concatenate trips.parquet of run directories (relative to RUNS); len_f is renamed f."""
    parts = []
    for d in dirs:
        t = pd.read_parquet(RUNS / d / "trips.parquet")
        t["trip_id"] = t["trip_id"].astype(str)
        if suffix:
            t["method"] = t["method"] + suffix
        parts.append(t.rename(columns={"len_f": "f"}))
    t = pd.concat(parts, ignore_index=True)
    key = ["method", "level", "trip_id"]
    dup = t[t.duplicated(key, keep=False)]
    if len(dup) and "f" in dup and (dup.groupby(key)["f"].nunique(dropna=False) > 1).any():
        raise ValueError(f"{dirs}: the same (method, level, trip) has different F in two run folders")
    return t.drop_duplicates(key)


def out(name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    return OUT / name
