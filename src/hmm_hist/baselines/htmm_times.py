"""HTMM path reconstruction (Li, Zhang, Gao, Sensors 2022, Section 3.4.2): meta paths.

A matched historical route gets, for every road segment, an enter time and a leave time by
time-and-distance interpolation between consecutive matched points (constant speed between
two matched points, Eq. 1-2). The travel time of the segment is leave - enter; this is the
``stime`` the HP-tree stores per node.

* Situation 1 / 2 (adjacent segments, or segments in between without matched points):
  the time at a segment boundary is interpolated linearly in driven distance between the
  two matched points around it. Eq. 1 and Eq. 2 are exactly this interpolation.
* Situation 3 (several matched points on one segment): the boundary is interpolated between
  the last matched point before it and the first one after it, so the points in the middle
  of the segment add nothing.
* The first segment's enter time is the first GPS time; the last segment's leave time is
  the last GPS time (their travel times cover only the driven part of the segment).

Project choice where the paper is silent (H7 in ``htmm.py``): a matched point that lies
behind the previous one along the route (GPS noise on one segment) is moved up to it, so
driven distance never decreases.
"""

from __future__ import annotations

import numpy as np

from ..graph import MIN_EDGE_LEN, RoadGraph


def point_offsets(graph: RoadGraph, edges: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Offset (m from the tail node) of each point projected on its own edge.

    Same formula as ``RoadGraph.project`` (the offset the matcher gave the candidate).
    """
    a = graph.node_xy[graph.edge_u[edges]]
    b = graph.node_xy[graph.edge_v[edges]]
    ab = b - a
    L2 = np.maximum((ab**2).sum(axis=1), MIN_EDGE_LEN**2)
    t = np.clip(((xy - a) * ab).sum(axis=1) / L2, 0.0, 1.0)
    return t * graph.edge_len[edges]


def boundary_times(D: np.ndarray, tm: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Time at driven distances ``B`` given matched points at distances ``D`` (non-decreasing)
    and times ``tm``: linear in distance between the two points around each boundary; a
    boundary exactly at a matched point takes the time of the first such point."""
    k = np.clip(np.searchsorted(D, B, "left"), 1, len(D) - 1)
    d0, d1, t0, t1 = D[k - 1], D[k], tm[k - 1], tm[k]
    span = d1 - d0
    w = np.where(span > 0, (np.clip(B, d0, d1) - d0) / np.where(span > 0, span, 1.0), 1.0)
    return t0 + (t1 - t0) * w


def meta_path_times(
    graph: RoadGraph, route, seg_starts, point_pos, xy, t
) -> tuple[np.ndarray, np.ndarray]:
    """(enter, leave) time of every position of ``route`` (NaN where a connected piece has
    fewer than two matched points). ``point_pos[i]`` is the route index of point i (-1 or
    None: unmatched); ``seg_starts`` are the route indices where connected pieces start."""
    route = np.asarray(route, dtype=np.int64)
    n = len(route)
    enter = np.full(n, np.nan)
    leave = np.full(n, np.nan)
    pos = np.array([-1 if p is None else int(p) for p in point_pos], dtype=np.int64)
    xy = np.asarray(xy, dtype=float)
    t = np.asarray(t, dtype=float)
    ok = np.flatnonzero(pos >= 0)
    if n == 0 or len(ok) == 0:
        return enter, leave
    off = np.zeros(len(pos))
    off[ok] = point_offsets(graph, route[pos[ok]], xy[ok])
    bounds = [*(int(s) for s in seg_starts), n]
    for s, e in zip(bounds[:-1], bounds[1:], strict=True):
        m = ok[(pos[ok] >= s) & (pos[ok] < e)]
        if len(m) < 2:
            continue
        cum = np.concatenate([[0.0], np.cumsum(graph.edge_len[route[s:e]])])
        D = np.maximum.accumulate(cum[pos[m] - s] + off[m])
        bt = boundary_times(D, t[m], cum[1:-1])
        enter[s:e] = np.concatenate([[t[m[0]]], bt])
        leave[s:e] = np.concatenate([bt, [t[m[-1]]]])
    return enter, leave


def travel_times(graph: RoadGraph, route, seg_starts, point_pos, xy, t) -> np.ndarray:
    """Travel time (s) per route position: leave - enter of its meta path."""
    enter, leave = meta_path_times(graph, route, seg_starts, point_pos, xy, t)
    return leave - enter
