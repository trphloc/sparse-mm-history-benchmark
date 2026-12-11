"""Synthetic city for tests and sanity runs (never evidence for a claim).

Drivers choose routes by a hidden cost (arterials are cheaper, plus per-trip noise), while
the HMM only sees geometric length. On a grid many routes tie in length, so the topology-only
matcher cannot tell which one was driven; history can, when it has enough support. Origin–
destination pairs follow a Zipf-like popularity so some edge pairs have high support and
others almost none.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .data import Trip
from .graph import RoadGraph, grid_graph


@dataclass
class SynthConfig:
    nx: int = 15
    ny: int = 15
    spacing: float = 100.0
    arterial_every: int = 4
    arterial_factor: float = 0.6
    trip_noise: float = 0.15  # lognormal sigma of per-trip edge cost noise
    n_popular_od: int = 40
    popular_share: float = 0.7
    zipf_a: float = 1.2
    min_route_len: float = 600.0
    speed: float = 10.0  # m/s
    dt: float = 5.0  # s between dense GPS fixes
    gps_sigma: float = 8.0  # m


class SyntheticCity:
    def __init__(self, cfg: SynthConfig, seed: int = 0):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.graph: RoadGraph = grid_graph(cfg.nx, cfg.ny, cfg.spacing)
        g = self.graph
        xy = g.node_xy
        a, b = xy[g.edge_u], xy[g.edge_v]
        horiz = np.isclose(a[:, 1], b[:, 1])
        line = np.where(horiz, a[:, 1], a[:, 0]) / cfg.spacing
        arterial = np.isclose(np.mod(line, cfg.arterial_every), 0)
        self.base_cost = g.edge_len * np.where(arterial, cfg.arterial_factor, 1.0)
        self.base_cost *= self.rng.uniform(0.9, 1.1, g.n_edges)
        self.popular = [self._random_od() for _ in range(cfg.n_popular_od)]
        w = 1.0 / np.arange(1, cfg.n_popular_od + 1) ** cfg.zipf_a
        self.popular_w = w / w.sum()

    def _random_od(self) -> tuple[int, int]:
        g = self.graph
        while True:
            o, d = self.rng.integers(0, g.n_nodes, 2)
            if np.linalg.norm(g.node_xy[o] - g.node_xy[d]) >= self.cfg.min_route_len:
                return int(o), int(d)

    def _route(self, o: int, d: int) -> list[int]:
        g = self.graph
        cost = self.base_cost * self.rng.lognormal(0.0, self.cfg.trip_noise, g.n_edges)
        M = csr_matrix((cost, (g.edge_u, g.edge_v)), shape=(g.n_nodes, g.n_nodes))
        _, pred = dijkstra(M, indices=o, return_predecessors=True)
        nodes = [d]
        while nodes[-1] != o:
            nodes.append(int(pred[nodes[-1]]))
        return g.nodes_to_edges(nodes[::-1])

    def trip(self, trip_id: int) -> Trip:
        cfg = self.cfg
        if self.rng.random() < cfg.popular_share:
            o, d = self.popular[self.rng.choice(cfg.n_popular_od, p=self.popular_w)]
        else:
            o, d = self._random_od()
        route = self._route(o, d)
        g = self.graph
        lens = g.edge_len[route]
        cum = np.concatenate([[0.0], np.cumsum(lens)])
        s = np.arange(0.0, cum[-1], cfg.speed * cfg.dt)
        if cum[-1] - s[-1] > 1e-6:
            s = np.append(s, cum[-1] - 1e-6)
        pos = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(route) - 1)
        pts = np.array(
            [g.point_on_edge(route[k], s_i - cum[k]) for k, s_i in zip(pos, s, strict=True)]
        )
        pts = pts + self.rng.normal(0.0, cfg.gps_sigma, pts.shape)
        return Trip(
            trip_id=trip_id,
            xy=pts,
            t=s / cfg.speed,
            route=list(route),
            point_pos=[int(p) for p in pos],
            meta={"od": (o, d)},
        )

    def trips(self, n: int, start_id: int = 0) -> list[Trip]:
        return [self.trip(start_id + i) for i in range(n)]
