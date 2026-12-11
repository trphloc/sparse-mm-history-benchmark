"""Connector generation: the candidate routes between two consecutive candidates.

Sources:
* ``sp``   shortest path on the road graph (always tried).
* ``ksp``  extra loop-free paths (Yen), for the T-K baseline.
* ``hist`` the most frequent route witnesses for the edge pair in history.
* ``efm``  the legacy EFM idea: repeatedly insert the most frequent intermediate edge,
           with depth/length limits and a connectivity check; unfilled sub-gaps are closed
           with a local shortest path and flagged ``sp_fill``.
Connectors with the same edge sequence are merged and keep the union of their sources.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .candidates import Candidate
from .graph import RoadGraph
from .history import HistoryIndex
from .routing import Router, route_length


@dataclass
class Connector:
    edges: tuple[int, ...]
    length: float
    sources: set[str] = field(default_factory=set)
    flags: set[str] = field(default_factory=set)
    score: float | None = None  # HTMM only: log transition probability of this local path

    @property
    def inner(self) -> tuple[int, ...]:
        return self.edges[1:-1]


@dataclass
class ConnectorConfig:
    k_shortest: int = 1
    history_routes: int = 0  # top-B witness routes; 0 = off
    efm_chain: bool = False
    efm_max_depth: int = 8
    backward_tol: float = 10.0


def efm_chain(
    graph: RoadGraph, hist: HistoryIndex, router: Router, a: int, b: int, depth: int, limit: float
) -> tuple[list[int], bool] | None:
    """Inner edges a -> b built from argmax intermediate edges; returns (inner, used_sp_fill)."""
    if graph.follows(a, b):
        return [], False
    st = hist.query(a, b) if depth > 0 else None
    if st is None or st.N == 0:
        nodes = router.node_path(int(graph.edge_v[a]), int(graph.edge_u[b]), limit)
        if nodes is None:
            return None
        return graph.nodes_to_edges(nodes), True
    best = max(st.edge_counts.values())
    choices = sorted(u for u, c in st.edge_counts.items() if c == best and u not in (a, b))
    if not choices:
        return None
    u = choices[0]
    left = efm_chain(graph, hist, router, a, u, depth - 1, limit)
    right = efm_chain(graph, hist, router, u, b, depth - 1, limit)
    if left is None or right is None:
        return None
    return left[0] + [u] + right[0], left[1] or right[1]


def build_connectors(
    graph: RoadGraph,
    router: Router,
    hist: HistoryIndex | None,
    a: Candidate,
    b: Candidate,
    limit: float,
    cfg: ConnectorConfig,
) -> list[Connector]:
    found: dict[tuple[int, ...], Connector] = {}

    def add(edges: tuple[int, ...], source: str, flag: str | None = None) -> None:
        if not graph.is_contiguous(edges):
            return
        L = route_length(graph, edges, a, b)
        if L > limit:
            return
        c = found.get(edges)
        if c is None:
            c = found[edges] = Connector(edges, L)
        c.sources.add(source)
        if flag:
            c.flags.add(flag)

    if cfg.k_shortest > 1:
        for p in router.k_shortest(a, b, cfg.k_shortest, limit, cfg.backward_tol):
            add(p, "ksp")
    sp = router.shortest(a, b, limit, cfg.backward_tol)
    if sp is not None:
        add(sp, "sp")

    if hist is not None and a.edge != b.edge:
        if cfg.history_routes > 0:
            st = hist.query(a.edge, b.edge)
            for inner, _ in st.routes.most_common(cfg.history_routes):
                add((a.edge, *inner, b.edge), "hist")
        if cfg.efm_chain:
            res = efm_chain(graph, hist, router, a.edge, b.edge, cfg.efm_max_depth, limit)
            if res is not None:
                inner, filled = res
                add((a.edge, *inner, b.edge), "efm", "sp_fill" if filled else None)
    return list(found.values())
