"""Trip records, sparsification and the test-split lock.

A ``Trip`` holds observed points (planar metres) and, when known, the reference route and
the reference edge/route position of each point (synthetic data, or pseudo-GT from dense
matching). Reference routes from a matcher are pseudo-GT, never independent ground truth.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class Trip:
    trip_id: int
    xy: np.ndarray  # (T, 2)
    t: np.ndarray | None = None  # (T,) seconds, optional
    vehicle: int | None = None
    start_time: str | None = None
    route: list[int] | None = None  # reference route (edge ids)
    point_pos: list[int] | None = None  # index into ``route`` for each point
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.xy)


def uniform_times(n: int, duration: float | None, fallback_dt: float = 9.6) -> np.ndarray:
    """APPROXIMATE per-point times when the export has only trip start/end.

    Spreads the trip duration evenly over its points (fallback: ``fallback_dt`` s per point
    when the duration is missing or invalid). The taxi export removed consecutive duplicate
    points, so stops are compressed. Not used for Porto, whose point times are exact.
    """
    if n <= 1:
        return np.zeros(n)
    if duration is None or not np.isfinite(duration) or duration <= 0:
        duration = fallback_dt * (n - 1)
    return np.linspace(0.0, float(duration), n)


def sparsify_every(trip: Trip, d: int) -> Trip:
    """Keep 1 in d points by index (first and last always kept). d=1 returns the trip."""
    n = len(trip)
    if d <= 1 or n <= 2:
        return trip
    idx = list(range(0, n, d))
    if idx[-1] != n - 1:
        idx.append(n - 1)
    return _subset(trip, idx, {"d": d})


def sparsify_interval(trip: Trip, dt: float) -> Trip:
    """Keep the first point, then each next point at least ``dt`` seconds after the last kept."""
    if trip.t is None:
        raise ValueError("trip has no timestamps")
    idx = [0]
    for i in range(1, len(trip)):
        if trip.t[i] - trip.t[idx[-1]] >= dt:
            idx.append(i)
    if idx[-1] != len(trip) - 1:
        idx.append(len(trip) - 1)
    return _subset(trip, idx, {"dt": dt})


def _subset(trip: Trip, idx: list[int], extra: dict) -> Trip:
    return Trip(
        trip_id=trip.trip_id,
        xy=trip.xy[idx],
        t=None if trip.t is None else trip.t[idx],
        vehicle=trip.vehicle,
        start_time=trip.start_time,
        route=trip.route,
        point_pos=None if trip.point_pos is None else [trip.point_pos[i] for i in idx],
        meta={**trip.meta, **extra, "kept_idx": idx},
    )


# --------------------------------------------------------------------------- test lock
class SplitLockedError(RuntimeError):
    pass


def unlock_test(prereg_path: str | os.PathLike | None) -> str | None:
    """Allow reading the final-test month; return the sha256 of the protocol file, if given.

    Test data may only be read when the environment variable HMM_HIST_CONFIRM=1 is set. In the
    original runs a locked analysis protocol was also required and its hash went into every run
    manifest; in this release the protocol file is optional (``None`` gives a ``None`` hash).
    """
    if os.environ.get("HMM_HIST_CONFIRM") != "1":
        raise SplitLockedError("test split is locked; set HMM_HIST_CONFIRM=1 for a confirm run")
    if prereg_path is None:
        return None
    if not Path(prereg_path).is_file():
        raise SplitLockedError(f"protocol file not found: {prereg_path}")
    return hashlib.sha256(Path(prereg_path).read_bytes()).hexdigest()


def unlock_test_range(
    start: str, end: str, prereg_path: str | os.PathLike | None, dataset: str | None = None
) -> str | None:
    """Unlock (and hash the protocol file) when a date range overlaps the test month.

    The test month comes from the dataset settings (``HMM_DATASET``, see ``datasets.py``).
    """
    from .datasets import get

    ts, te = get(dataset).test
    test_start, test_end = pd.Timestamp(ts), pd.Timestamp(te)
    if pd.Timestamp(start) < test_end and pd.Timestamp(end) > test_start:
        return unlock_test(prereg_path)
    return None
