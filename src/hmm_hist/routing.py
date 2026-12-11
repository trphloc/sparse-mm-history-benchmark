"""Shortest paths between candidates (bounded Dijkstra) and k-shortest paths (Yen).

A route between candidate ``a`` (on edge ea) and ``b`` (on edge eb) is a full edge
sequence ``(ea, ..., eb)``. Its length is measured from the projected point on ea to the
projected point on eb; the first and last edges are not counted in full.
"""

from __future__ import annotations

import heapq
import itertools
import math

import networkx as nx

from .candidates import Candidate
from .graph import RoadGraph


def route_length(graph: RoadGraph, edges: tuple[int, ...], a: Candidate, b: Candidate) -> float:
    """Driven length of ``edges`` from candidate a to candidate b (see module doc)."""
    if len(edges) == 1:
        return max(0.0, b.offset - a.offset)
    first = graph.edge_len[edges[0]] - a.offset
    inner = graph.edge_len[list(edges[1:-1])].sum() if len(edges) > 2 else 0.0
    return float(first + inner + b.offset)


def bounded_dijkstra(
    indptr: list,
    indices: list,
    weights: list,
    src: int,
    limit: float,
    targets: set[int] | None = None,
) -> tuple[dict[int, float], dict[int, int], bool]:
    """Dijkstra from ``src`` over a CSR graph, settling only nodes with distance <= limit.

    If ``targets`` is given, stop as soon as all of them are settled (their distances and
    predecessors are then final and identical to a full search). Returns (dist, pred,
    complete) where ``dist`` holds settled nodes only and ``complete`` is True when the
    whole ball of radius ``limit`` was explored. Pure Python on purpose: scipy's csgraph
    allocates arrays over the whole graph on every call.
    """
    dist: dict[int, float] = {src: 0.0}
    pred: dict[int, int] = {}
    done: set[int] = set()
    left = set(targets) if targets is not None else None
    heap = [(0.0, src)]
    while heap:
        d, u = heapq.heappop(heap)
        if u in done:
            continue
        done.add(u)
        if left is not None:
            left.discard(u)
            if not left:
                return {x: dist[x] for x in done}, pred, False
        for k in range(indptr[u], indptr[u + 1]):
            v = indices[k]
            nd = d + weights[k]
            if nd <= limit and nd < dist.get(v, math.inf):
                dist[v] = nd
                pred[v] = u
                heapq.heappush(heap, (nd, v))
    return {x: dist[x] for x in done}, pred, True


class Router:
    """Bounded single-source Dijkstra on the node graph, cached per (source, limit).

    A cached search may have stopped early at its targets; asking for a node it did not
    settle reruns the search with the union of targets (or in full when no targets).
    """

    def __init__(self, graph: RoadGraph, cache_size: int = 4000):
        self.g = graph
        A = graph.node_adj
        self._fwd = (A.indptr.tolist(), A.indices.tolist(), A.data.tolist())
        At = A.T.tocsr()
        self._bwd = (At.indptr.tolist(), At.indices.tolist(), At.data.tolist())
        self._cache: dict[tuple[int, float], tuple[dict, dict, bool, set | None]] = {}
        self._cache_size = cache_size
        self._nx: nx.DiGraph | None = None
        self._kcache: dict = {}

    def clear(self) -> None:
        self._cache.clear()
        self._kcache.clear()

    def from_node(
        self, src: int, limit: float, targets: set[int] | None = None
    ) -> tuple[dict, dict]:
        """Settled distances/predecessors from ``src``; covers ``targets`` (None = all)."""
        key = (src, round(limit, 1))
        hit = self._cache.get(key)
        if hit is not None:
            dist, pred, complete, old = hit
            if complete or (targets is not None and all(t in dist for t in targets)):
                return dist, pred
            targets = None if targets is None or old is None else set(targets) | old
        dist, pred, complete = bounded_dijkstra(*self._fwd, src, limit, targets)
        if len(self._cache) >= self._cache_size:
            self._cache.clear()
        self._cache[key] = (dist, pred, complete, None if targets is None else set(targets))
        return dist, pred

    def prefetch(self, src: int, limit: float, targets: set[int]) -> None:
        """One search from ``src`` that settles every node in ``targets`` (if reachable)."""
        self.from_node(src, limit, targets)

    def node_path(self, src: int, dst: int, limit: float) -> list[int] | None:
        dist, pred = self.from_node(src, limit, {dst})
        if dst not in dist:
            return None
        path = [dst]
        while path[-1] != src:
            path.append(pred[path[-1]])
        return path[::-1]

    def shortest(
        self, a: Candidate, b: Candidate, limit: float, backward_tol: float = 10.0
    ) -> tuple[int, ...] | None:
        """Shortest full edge sequence from candidate a to b, or None beyond ``limit``.

        If both candidates sit on the same edge and b is not behind a by more than
        ``backward_tol`` metres (GPS noise), the route is that single edge.
        """
        g = self.g
        if a.edge == b.edge and b.offset >= a.offset - backward_tol:
            return (a.edge,)
        head = int(g.edge_v[a.edge])
        tail = int(g.edge_u[b.edge])
        base = (g.edge_len[a.edge] - a.offset) + b.offset
        if base > limit:
            return None
        # Search with the step-wide ``limit`` (shared by all candidate pairs, so cached once
        # per head node) and check this pair's own budget afterwards; the path is the same.
        dist, _ = self.from_node(head, limit, {tail})
        if tail not in dist or dist[tail] > limit - base:
            return None
        nodes = self.node_path(head, tail, limit)
        assert nodes is not None
        return (a.edge, *g.nodes_to_edges(nodes), b.edge)

    def k_shortest(
        self, a: Candidate, b: Candidate, k: int, limit: float, backward_tol: float = 10.0
    ) -> list[tuple[int, ...]]:
        """Up to k loop-free routes a -> b in increasing length (Yen, via networkx)."""
        g = self.g
        sp = self.shortest(a, b, limit, backward_tol)
        if sp is None:
            return []
        if len(sp) == 1 or k <= 1:
            return [sp]
        if self._nx is None:
            G = nx.DiGraph()
            for e in range(g.n_edges):
                u, v = int(g.edge_u[e]), int(g.edge_v[e])
                if g.edge_between(u, v) == e:
                    G.add_edge(u, v, length=float(g.edge_len[e]))
            self._nx = G
        head = int(g.edge_v[a.edge])
        tail = int(g.edge_u[b.edge])
        base = (g.edge_len[a.edge] - a.offset) + b.offset
        out: list[tuple[int, ...]] = []
        for nodes in self._k_node_paths(head, tail, k, limit - base):
            out.append((a.edge, *g.nodes_to_edges(nodes), b.edge))
        return out

    def _k_node_paths(self, head: int, tail: int, k: int, budget: float) -> list[list[int]]:
        """Yen's k shortest loop-free node paths head -> tail with length <= budget.

        Search is restricted to nodes v with d(head, v) + d(v, tail) <= budget (an exact
        pruning: no path within budget can leave that set), and results are cached.
        """
        key = (head, tail, k, round(budget, 1))
        hit = self._kcache.get(key)
        if hit is not None:
            return hit
        d1, _ = self.from_node(head, budget)  # targets=None -> full ball, needed for pruning
        d2, _, _ = bounded_dijkstra(*self._bwd, tail, budget)
        inside = [v for v, dv in d1.items() if dv + d2.get(v, math.inf) <= budget + 1e-9]
        if (head in d2 or head == tail) and tail not in d1:
            # from_node caches by round(limit, 1): a ball cached for a slightly smaller limit
            # can miss a tail that lies right at the budget, and networkx then raised
            # NodeNotFound on a large run. Only this case is recomputed exactly,
            # so every call that worked before gives the same result.
            d1, _, _ = bounded_dijkstra(*self._fwd, head, budget)
            inside = [v for v, dv in d1.items() if dv + d2.get(v, math.inf) <= budget + 1e-9]
        res: list[list[int]] = []
        if (head in d2 or head == tail) and tail in inside and head in inside:
            assert self._nx is not None
            sub = self._nx.subgraph(inside)
            for nodes in itertools.islice(nx.shortest_simple_paths(sub, head, tail, "length"), k):
                if self.g.path_length(self.g.nodes_to_edges(nodes)) > budget + 1e-9:
                    break
                res.append(nodes)
        if len(self._kcache) >= self._cache_size:
            self._kcache.clear()
        self._kcache[key] = res
        return res
