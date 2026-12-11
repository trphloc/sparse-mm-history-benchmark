"""The vectorised HistoryIndex.query must return exactly what the old per-trip loop returned.

Checked against ``_query_loop`` (the previous implementation, kept as reference; it produced
every reported result) and ``brute_force_stats`` (away from exact boundaries: it sums lengths
in Python order, the loop with numpy, so at inner length == dmax the two can differ):
N, every edge count, every route count, and the insertion order of
the routes Counter (``most_common`` breaks ties by it, and the connectors use it).
Graphs with equal edge lengths make ties common; dmax is also set exactly to an inner
length that occurs, so the boundary case (inner length == dmax) is exercised.
"""

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from hmm_hist.graph import grid_graph
from hmm_hist.history import HistoryIndex, brute_force_stats

G = grid_graph(4, 4, 100.0)  # all edges 100 m: many equal inner lengths (ties)
G_IRR = grid_graph(5, 4, 37.3)  # non-integer lengths for the cumulative-sum path


def _walks(g, rng, n_trips, max_len):
    trips = []
    for _ in range(n_trips):
        nodes = [int(rng.integers(0, g.n_nodes))]
        for _ in range(int(rng.integers(2, max_len))):
            outs = g.node_adj[nodes[-1]].indices
            nodes.append(int(rng.choice(outs)))
        trips.append([g.edge_between(a, b) for a, b in zip(nodes[:-1], nodes[1:], strict=False)])
    return trips


def _same(fast, ref):
    assert fast.N == ref.N
    assert list(fast.routes.items()) == list(ref.routes.items())  # values and order
    assert dict(fast.edge_counts) == dict(ref.edge_counts)
    assert all(type(u) is int for r in fast.routes for u in r)


def _inner_lengths(g, trips):
    out = set()
    for t in trips:
        cum = np.concatenate([[0.0], np.cumsum(g.edge_len[t])])
        for i in range(len(t)):
            for j in range(i + 1, len(t)):
                out.add(float(g.edge_len[t[i + 1 : j]].sum()) if j > i + 1 else 0.0)
        del cum
    return sorted(out)


@settings(max_examples=80, deadline=None)
@given(st.integers(0, 100_000), st.sampled_from([G, G_IRR]), st.integers(1, 12))
def test_fast_query_equals_loop_and_brute_force(seed, g, n_trips):
    rng = np.random.default_rng(seed)
    trips = _walks(g, rng, n_trips, 20)
    lens = _inner_lengths(g, trips)
    for dmax in (lens[len(lens) // 2], lens[-1], 1e9, 150.0):  # exact boundary values too
        h = HistoryIndex(g, trips, dmax)
        edges = sorted({e for t in trips for e in t})
        pairs = [(int(rng.choice(edges)), int(rng.choice(edges))) for _ in range(25)]
        pairs += [
            (t[i], t[j]) for t in trips[:3] for i, j in [(0, len(t) - 1), (0, 1)] if len(t) > 1
        ]
        for a, b in pairs:
            fast, ref = h.query(a, b), h._query_loop(a, b)
            _same(fast, ref)
            if dmax in (1e9, 150.0):  # brute force sums in Python order: differs at exact ties
                _same(fast, brute_force_stats(g, trips, dmax, a, b))


def test_loops_and_repeated_trips_keep_order():
    g = G
    nodes = [0, 1, 5, 4, 0, 1, 2, 6, 5, 1, 2, 3]  # a=(0,1) and b=(1,2) repeat
    t = [g.edge_between(a, b) for a, b in zip(nodes[:-1], nodes[1:], strict=False)]
    other = [
        g.edge_between(a, b)
        for a, b in zip([0, 1, 2, 6, 5, 1, 2], [1, 2, 6, 5, 1, 2, 3], strict=False)
    ]
    trips = [other, t, other, t, t]
    h = HistoryIndex(g, trips, 10_000)
    for a in set(t):
        for b in set(t):
            _same(h.query(a, b), h._query_loop(a, b))


def test_dmax_boundary_uses_direct_sum():
    trips = _walks(G_IRR, np.random.default_rng(7), 30, 25)
    for dmax in _inner_lengths(G_IRR, trips)[1:40]:
        h = HistoryIndex(G_IRR, trips, dmax)
        for t in trips[:10]:
            if len(t) > 2:
                _same(h.query(t[0], t[-1]), h._query_loop(t[0], t[-1]))


def test_exact_grouping_fallback_matches():
    """If the hash grouping reports a collision, the exact grouping gives the same result."""
    trips = _walks(G, np.random.default_rng(3), 12, 18)
    h = HistoryIndex(G, trips, 1e9)
    orig = h._group_routes
    h._group_routes = lambda s0, n: (*orig(s0, n)[:2], False)
    for t in trips:
        if t[0] != t[-1]:
            _same(h._compute(t[0], t[-1]), h._query_loop(t[0], t[-1]))
