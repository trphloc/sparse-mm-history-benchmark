"""Directed road graph with straight-segment edges.

Every edge is one straight segment between two nodes (as in the legacy EFM code, where an
edge is a pair of consecutive OSM nodes). Coordinates are planar metres in a projected CRS.

Edge ids are dense integers 0..E-1. External ids (e.g. the legacy ``(osm_u, osm_v)`` pair)
are kept in ``edge_ext`` so results can be mapped back to the old pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import csr_matrix
from shapely import STRtree, linestrings

MIN_EDGE_LEN = 0.01  # metres; avoids zero weights in sparse Dijkstra


@dataclass
class RoadGraph:
    node_xy: np.ndarray  # (V, 2) float, metres
    edge_u: np.ndarray  # (E,) int, tail node
    edge_v: np.ndarray  # (E,) int, head node
    edge_ext: list = field(default_factory=list)  # external id per edge (optional)
    node_ext: list = field(default_factory=list)  # external id per node (optional)
    crs: str = "local"

    def __post_init__(self) -> None:
        self.node_xy = np.asarray(self.node_xy, dtype=float)
        self.edge_u = np.asarray(self.edge_u, dtype=np.int64)
        self.edge_v = np.asarray(self.edge_v, dtype=np.int64)
        if len(self.edge_u) != len(self.edge_v):
            raise ValueError("edge_u and edge_v differ in length")
        a = self.node_xy[self.edge_u]
        b = self.node_xy[self.edge_v]
        self.edge_len = np.maximum(np.linalg.norm(b - a, axis=1), MIN_EDGE_LEN)
        d = b - a
        self.edge_heading = np.degrees(np.arctan2(d[:, 0], d[:, 1])) % 360.0  # 0 = north
        self._pair_to_edge: dict[tuple[int, int], int] = {}
        for e, (u, v) in enumerate(zip(self.edge_u.tolist(), self.edge_v.tolist(), strict=True)):
            prev = self._pair_to_edge.get((u, v))
            if prev is None or self.edge_len[e] < self.edge_len[prev]:
                self._pair_to_edge[(u, v)] = e
        n = self.n_nodes
        # Node-level adjacency for Dijkstra (shortest parallel edge kept).
        keys = list(self._pair_to_edge.items())
        rows = np.array([k[0] for k, _ in keys], dtype=np.int64)
        cols = np.array([k[1] for k, _ in keys], dtype=np.int64)
        w = np.array([self.edge_len[e] for _, e in keys], dtype=float)
        self.node_adj = csr_matrix((w, (rows, cols)), shape=(n, n))
        self._tree: STRtree | None = None
        self._segs = None

    # ------------------------------------------------------------------ basic info
    @property
    def n_nodes(self) -> int:
        return len(self.node_xy)

    @property
    def n_edges(self) -> int:
        return len(self.edge_u)

    def edge_between(self, u: int, v: int) -> int | None:
        """Edge id for the node pair (u, v), or None."""
        return self._pair_to_edge.get((u, v))

    def follows(self, e1: int, e2: int) -> bool:
        """True if edge e2 can be driven directly after e1."""
        return bool(self.edge_v[e1] == self.edge_u[e2])

    def is_contiguous(self, edges) -> bool:
        return all(self.follows(a, b) for a, b in zip(edges[:-1], edges[1:], strict=True))

    def path_length(self, edges) -> float:
        return float(self.edge_len[list(edges)].sum()) if len(edges) else 0.0

    def nodes_to_edges(self, nodes) -> list[int]:
        out = []
        for u, v in zip(nodes[:-1], nodes[1:], strict=True):
            e = self.edge_between(int(u), int(v))
            if e is None:
                raise ValueError(f"no edge between nodes {u} -> {v}")
            out.append(e)
        return out

    # ------------------------------------------------------------------ geometry
    def _ensure_index(self) -> None:
        if self._tree is None:
            coords = np.stack([self.node_xy[self.edge_u], self.node_xy[self.edge_v]], axis=1)
            self._segs = linestrings(coords)
            self._tree = STRtree(self._segs)

    def edges_near(self, x: float, y: float, radius: float) -> np.ndarray:
        """Ids of edges whose segment lies within ``radius`` metres of (x, y)."""
        from shapely import points

        self._ensure_index()
        assert self._tree is not None
        return np.asarray(
            self._tree.query(points(x, y), predicate="dwithin", distance=radius), dtype=np.int64
        )

    def project(self, edges: np.ndarray, x: float, y: float):
        """Project (x, y) onto each edge. Returns (offset_from_tail, distance, px, py)."""
        a = self.node_xy[self.edge_u[edges]]
        b = self.node_xy[self.edge_v[edges]]
        ab = b - a
        L2 = np.maximum((ab**2).sum(axis=1), MIN_EDGE_LEN**2)
        p = np.array([x, y], dtype=float)
        t = np.clip(((p - a) * ab).sum(axis=1) / L2, 0.0, 1.0)
        proj = a + ab * t[:, None]
        dist = np.linalg.norm(proj - p, axis=1)
        offset = t * self.edge_len[edges]
        return offset, dist, proj[:, 0], proj[:, 1]

    def point_on_edge(self, e: int, offset: float) -> tuple[float, float]:
        a = self.node_xy[self.edge_u[e]]
        b = self.node_xy[self.edge_v[e]]
        t = 0.0 if self.edge_len[e] <= MIN_EDGE_LEN else min(max(offset / self.edge_len[e], 0), 1)
        p = a + (b - a) * t
        return float(p[0]), float(p[1])


def grid_graph(nx_: int, ny_: int, spacing: float = 100.0, bidirectional: bool = True) -> RoadGraph:
    """Manhattan grid; node (i, j) has id j * nx_ + i and position (i*spacing, j*spacing)."""
    xy = np.array([(i * spacing, j * spacing) for j in range(ny_) for i in range(nx_)], dtype=float)
    us, vs = [], []

    def nid(i: int, j: int) -> int:
        return j * nx_ + i

    for j in range(ny_):
        for i in range(nx_):
            for di, dj in ((1, 0), (0, 1)):
                i2, j2 = i + di, j + dj
                if i2 < nx_ and j2 < ny_:
                    us.append(nid(i, j))
                    vs.append(nid(i2, j2))
                    if bidirectional:
                        us.append(nid(i2, j2))
                        vs.append(nid(i, j))
    return RoadGraph(xy, np.array(us), np.array(vs), crs="grid")
