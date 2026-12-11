"""Candidate edges for one GPS observation and the Gaussian emission score."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .graph import RoadGraph


@dataclass(frozen=True)
class Candidate:
    edge: int
    offset: float  # metres from the edge's tail node to the projected point
    dist: float  # metres from the GPS point to the edge
    x: float
    y: float


def find_candidates(
    graph: RoadGraph, x: float, y: float, radius: float, max_k: int
) -> list[Candidate]:
    """Up to ``max_k`` nearest edges within ``radius`` metres, nearest first.

    Ties in distance are broken by edge id so results are deterministic.
    """
    edges = graph.edges_near(x, y, radius)
    if len(edges) == 0:
        return []
    off, dist, px, py = graph.project(edges, x, y)
    keep = dist <= radius
    edges, off, dist, px, py = edges[keep], off[keep], dist[keep], px[keep], py[keep]
    order = np.lexsort((edges, dist))[:max_k]
    return [
        Candidate(int(edges[i]), float(off[i]), float(dist[i]), float(px[i]), float(py[i]))
        for i in order
    ]


def emission_logp(dist: float, sigma: float) -> float:
    """Log of the Gaussian GPS-error density, without the constant term (Newson–Krumm)."""
    return -0.5 * (dist / sigma) ** 2
