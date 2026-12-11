"""External classic baselines from the FMM library (Yang & Gidófalvi 2018,
github.com/cyang-kth/fmm @19ef34e, Apache-2.0), presets ``FMM`` and ``ST-M``.

* ``FMM``  — fast map matching: HMM with a precomputed upper-bounded origin-destination
  table (UBODT). Emission: Gaussian of the GPS-to-edge distance (``gps_error``). Transition:
  ratio of straight-line to network distance. A pair whose network distance exceeds the UBODT
  bound ``delta`` cannot be connected.
* ``ST-M`` — the library's STMATCH: same spatial scores, shortest paths searched on demand
  and bounded by ``factor * vmax * Δt`` (Δt from the GPS timestamps). This is *not* the full
  ST-Matching of Lou et al. 2009: the temporal (speed-cosine) score is absent. Reported as
  "ST-Matching (FMM library STMATCH, spatial + speed bound)".

The library is only installed in the Docker image ``docker/fmm/Dockerfile``; it is imported
lazily, so this module (and its tests) load without it.

Project choices:

* The library returns an empty path when any two consecutive points cannot be connected
  (or a point has no candidate). We cut the trip the way T-SP starts a new connected segment:
  from a start point, the longest window that the library can match is found by binary
  search; the next window starts at the first point after it. A window of one point that
  cannot be matched is skipped (its point counts as unmatched).
* ``ext_reverse_tol`` is passed as the library's ``reverse_tolerance`` (default 0: no backward
  move along one edge). Added to the tuning grid after the first dev run (``--ext-rt``).
* Edge ids of the exported network (``scripts/fmm_network.py``) are this repo's edge ids,
  so the library's ``cpath`` is directly a route of ours.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path

import numpy as np

# backend(xy, t) -> (cpath, indices) or None. indices[i] = position in cpath of point i.
Backend = Callable[[np.ndarray, np.ndarray | None], "tuple[list[int], list[int]] | None"]

_LIB: dict = {}  # loaded once in the parent process; forked workers share it


def ext_dir() -> Path:
    """Folder with the exported network and UBODT of the current dataset."""
    d = os.environ.get("HMM_FMM_DIR")
    if d:
        return Path(d)
    return Path("data/fmm") / os.environ.get("HMM_DATASET", "porto")


def _load(kind: str):
    """(model, config class) for kind in {"fmm", "stmatch"}; loads network once."""
    key = (kind, str(ext_dir()))
    if key in _LIB:
        return _LIB[key]
    import fmm  # only inside the Docker image

    d = ext_dir()
    net_key = ("net", str(d))
    if net_key not in _LIB:
        network = fmm.Network(str(d / "edges.shp"), "id", "source", "target")
        _LIB[net_key] = (network, fmm.NetworkGraph(network))
    network, graph = _LIB[net_key]
    if kind == "fmm":
        meta = json.loads((d / "ubodt.json").read_text())
        ubodt = fmm.UBODT.read_ubodt_binary(str(d / meta["file"]))
        _LIB[key] = (fmm.FastMapMatch(network, graph, ubodt), fmm.FastMapMatchConfig)
    else:
        _LIB[key] = (fmm.STMATCH(network, graph), fmm.STMATCHConfig)
    return _LIB[key]


def library_backend(cfg) -> Backend:
    """Backend calling the FMM library with the parameters of a MatcherConfig."""
    kind = "fmm" if cfg.decoder == "fmm" else "stmatch"
    model, conf_cls = _load(kind)
    if kind == "fmm":
        conf = conf_cls(
            int(cfg.max_cands),
            float(cfg.radius),
            float(cfg.ext_gps_error),
            float(cfg.ext_reverse_tol),
        )
    else:
        conf = conf_cls(
            int(cfg.max_cands),
            float(cfg.radius),
            float(cfg.ext_gps_error),
            float(cfg.ext_vmax),
            float(cfg.ext_factor),
            float(cfg.ext_reverse_tol),
        )

    def run(xy: np.ndarray, t: np.ndarray | None):
        import fmm

        pts = ",".join(f"{x:.3f} {y:.3f}" for x, y in xy)
        wkt = f"LINESTRING({pts})" if len(xy) > 1 else f"LINESTRING({pts},{pts})"
        if kind == "stmatch" and t is not None and len(xy) > 1:
            line = fmm.wkt2linestring(wkt)
            traj = fmm.Trajectory(0, line, fmm.DoubleVector([float(v) for v in t]))
            r = model.match_traj(traj, conf)
        else:
            r = model.match_wkt(wkt, conf)
        cpath = [int(e) for e in r.cpath]
        if not cpath:
            return None
        idx = [int(i) for i in r.indices]
        if len(xy) == 1:
            idx = idx[:1]
        return cpath, idx

    return run


def windows(n: int, ok: Callable[[int, int], bool]) -> list[tuple[int, int]]:
    """Maximal matchable windows [s, e) covering 0..n-1 from left to right.

    ``ok(s, e)`` says whether points s..e-1 can be matched as one piece. From each start the
    longest matchable window is found by binary search (matchability is assumed monotone in
    e: adding points after an unconnectable pair keeps it unconnectable). A start whose
    single point cannot be matched is skipped.
    """
    out, s = [], 0
    while s < n:
        # smallest matchable window from s: one point, else two points (a lone point may not
        # be matchable on its own); neither -> skip the point
        if ok(s, s + 1):
            lo = s + 1
        elif s + 2 <= n and ok(s, s + 2):
            lo = s + 2
        else:
            s += 1
            continue
        hi = n
        if ok(s, hi):
            lo = hi
        while hi - lo > 1:  # invariant: ok(s, lo) and not ok(s, hi)
            mid = (lo + hi) // 2
            if ok(s, mid):
                lo = mid
            else:
                hi = mid
        out.append((s, lo))
        s = lo
    return out


def match_pieces(xy: np.ndarray, t: np.ndarray | None, backend: Backend):
    """Run ``backend`` on maximal windows; returns [(start, end, cpath, indices)]."""
    xy = np.asarray(xy, dtype=float)
    memo: dict[tuple[int, int], object] = {}

    def res(s: int, e: int):
        if (s, e) not in memo:
            memo[(s, e)] = backend(xy[s:e], None if t is None else np.asarray(t)[s:e])
        return memo[(s, e)]

    pieces = []
    for s, e in windows(len(xy), lambda s, e: res(s, e) is not None):
        cpath, idx = res(s, e)  # type: ignore[misc]
        pieces.append((s, e, cpath, idx))
    return pieces
