import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from hmm_hist.candidates import Candidate, find_candidates
from hmm_hist.connectors import ConnectorConfig, build_connectors, efm_chain
from hmm_hist.data import SplitLockedError, Trip, sparsify_every, unlock_test, unlock_test_range
from hmm_hist.graph import grid_graph
from hmm_hist.history import HistoryIndex, brute_force_stats
from hmm_hist.matcher import Matcher, preset
from hmm_hist.metrics import edge_prf, length_prf, route_mismatch_fraction
from hmm_hist.routing import Router, route_length
from hmm_hist.scoring import ScoreConfig, h_score, lam, transition_score

G = grid_graph(4, 4, 100.0)  # node id = j*4 + i at (100 i, 100 j)


def E(u, v):
    e = G.edge_between(u, v)
    assert e is not None
    return e


def path(*nodes):
    return [E(a, b) for a, b in zip(nodes[:-1], nodes[1:], strict=False)]


# ------------------------------------------------------------------------- graph
def test_grid_shape():
    assert G.n_nodes == 16
    assert G.n_edges == 2 * 2 * 4 * 3  # both directions, 3 edges per row/col, 4 rows + 4 cols
    assert np.allclose(G.edge_len, 100.0)
    assert G.follows(E(0, 1), E(1, 2)) and not G.follows(E(0, 1), E(2, 3))


def test_candidates_projection():
    c = find_candidates(G, 50.0, 7.0, radius=20, max_k=3)
    assert c[0].edge in (E(0, 1), E(1, 0))
    assert c[0].dist == pytest.approx(7.0)
    off = {E(0, 1): 50.0, E(1, 0): 50.0}
    assert c[0].offset == pytest.approx(off[c[0].edge])
    assert all(x.dist <= 20 for x in c)


# ------------------------------------------------------------------------- routing
def test_shortest_and_length():
    r = Router(G)
    a = Candidate(E(0, 1), 50.0, 0, 50, 0)
    b = Candidate(E(2, 3), 30.0, 0, 230, 0)
    p = r.shortest(a, b, limit=1000)
    assert p == (E(0, 1), E(1, 2), E(2, 3))
    assert route_length(G, p, a, b) == pytest.approx(50 + 100 + 30)
    same = Candidate(E(0, 1), 80.0, 0, 80, 0)
    assert r.shortest(a, same, 1000) == (E(0, 1),)
    assert route_length(G, (E(0, 1),), a, same) == pytest.approx(30)
    assert r.shortest(a, b, limit=100) is None


def test_k_shortest_distinct_and_sorted():
    r = Router(G)
    a = Candidate(E(0, 1), 50.0, 0, 50, 0)
    b = Candidate(E(9, 10), 50.0, 0, 150, 200)
    ps = r.k_shortest(a, b, 3, limit=2000)
    assert len(ps) == 3 and len(set(ps)) == 3
    lens = [route_length(G, p, a, b) for p in ps]
    assert lens == sorted(lens)


# ------------------------------------------------------------------------- history
def test_history_semantics_hand_case():
    t1 = path(0, 1, 2, 3, 7)  # a=(0,1) ... b=(3,7), inner (1,2),(2,3)
    t2 = path(0, 1, 5, 6, 7, 3)  # different route, no b=(3,7)
    t3 = path(0, 1, 5, 6, 2, 3, 7)
    trips = [t1, t2, t3, t1]
    h = HistoryIndex(G, trips, dmax=1000)
    a, b = E(0, 1), E(3, 7)
    s = h.query(a, b)
    assert s.N == 3
    assert s.edge_counts[E(2, 3)] == 3
    assert s.edge_counts[E(1, 2)] == 2
    assert s.routes[(E(1, 2), E(2, 3))] == 2
    assert s.ratio(E(5, 6)) == pytest.approx(1 / 3)
    assert h.query(b, a).N == 0  # order matters
    assert h.query(a, a).N == 0
    h_small = HistoryIndex(G, trips, dmax=250)  # t3 inner = 400 m > 250
    assert h_small.query(a, b).N == 2
    tiny = HistoryIndex(G, trips, dmax=1000, cache_limit=1)  # cache emptied every query
    assert [tiny.query(a, b).N, tiny.query(b, a).N, tiny.query(a, b).N] == [3, 0, 3]


def test_history_counts_trip_once_with_loops():
    loop = path(0, 1, 5, 4, 0, 1, 2)  # a=(0,1) twice
    h = HistoryIndex(G, [loop], dmax=10_000)
    s = h.query(E(0, 1), E(1, 2))
    assert s.N == 1
    assert s.routes == {(): 1}  # shortest valid span is the direct one
    s2 = h.query(E(1, 5), E(1, 2))
    assert s2.N == 1 and s2.edge_counts[E(0, 1)] == 1


@st.composite
def walks(draw):
    rng = np.random.default_rng(draw(st.integers(0, 10_000)))
    trips = []
    for _ in range(draw(st.integers(1, 8))):
        n = int(rng.integers(0, 16))
        nodes = [n]
        for _ in range(int(rng.integers(2, 14))):
            outs = G.node_adj[nodes[-1]].indices
            nodes.append(int(rng.choice(outs)))
        trips.append(path(*nodes))
    return trips


@settings(max_examples=60, deadline=None)
@given(walks(), st.sampled_from([150.0, 350.0, 10_000.0]))
def test_history_matches_brute_force(trips, dmax):
    h = HistoryIndex(G, trips, dmax)
    edges = sorted({e for t in trips for e in t})
    for a in edges[:6]:
        for b in edges[-6:]:
            fast, ref = h.query(a, b), brute_force_stats(G, trips, dmax, a, b)
            assert fast.N == ref.N
            assert dict(fast.edge_counts) == dict(ref.edge_counts)
            assert dict(fast.routes) == dict(ref.routes)


# ------------------------------------------------------------------------- connectors
def test_efm_chain_and_history_connectors():
    via_top = path(0, 1, 2, 3, 7, 11)  # history drivers go along the top row
    h = HistoryIndex(G, [via_top] * 5, dmax=2000)
    r = Router(G)
    a, b = E(0, 1), E(7, 11)
    inner, filled = efm_chain(G, h, r, a, b, depth=6, limit=2000)
    assert (a, *inner, b) == tuple(via_top) and not filled
    ca = Candidate(a, 50, 0, 50, 0)
    cb = Candidate(b, 50, 0, 300, 150)
    conns = build_connectors(
        G, r, h, ca, cb, 2000, ConnectorConfig(history_routes=2, efm_chain=True)
    )
    srcs = {c.edges: c.sources for c in conns}
    assert {"hist", "efm"} <= srcs[tuple(via_top)]
    assert all(G.is_contiguous(c.edges) for c in conns)


# ------------------------------------------------------------------------- scoring
def test_lambda_modes_and_zero_support():
    for mode in ("fixed", "fixed_tau", "shrink", "alt"):
        assert lam(0, ScoreConfig(lam_mode=mode)) == 0.0
    assert lam(5, ScoreConfig(lam_mode="shrink", lam0=2, alpha=5)) == pytest.approx(1.0)
    assert lam(2, ScoreConfig(lam_mode="fixed_tau", tau=3)) == 0.0
    assert lam(3, ScoreConfig(lam_mode="fixed_tau", tau=3, lam0=1.5)) == 1.5
    assert lam(10**6, ScoreConfig(lam_mode="alt", lam0=1, alpha=5)) == pytest.approx(1.0)


def test_h_score_conventions():
    trips = [path(0, 1, 2, 3)] * 3 + [path(0, 1, 5, 6, 2, 3)]
    h = HistoryIndex(G, trips, dmax=2000)
    s = h.query(E(0, 1), E(2, 3))
    cfg = ScoreConfig(eps=1e-3)
    assert h_score((E(1, 2),), s, cfg) == pytest.approx(math.log(1e-3 + 0.75))
    assert h_score((), s, cfg) == pytest.approx(math.log(1e-3 + 0.0))
    assert h_score((E(1, 2),), h.query(E(2, 3), E(0, 1)), cfg) == 0.0
    # no history: transition = Newson–Krumm term only
    no = h.query(E(3, 2), E(0, 1))
    tcfg = ScoreConfig(lam_mode="fixed", beta=50)
    assert transition_score(150, 100, (), no, tcfg) == pytest.approx(-1.0)


# ------------------------------------------------------------------------- matcher
def test_tsp_recovers_noise_free_route():
    route = path(0, 1, 2, 6, 10, 11)
    pts = []
    for e in route:
        for off in (20.0, 60.0):
            pts.append(G.point_on_edge(e, off))
    m = Matcher(G, preset("T-SP"))
    res = m.match(np.array(pts))
    assert res.route == route
    assert res.n_segments == 1 and not res.failed
    assert [route[p] for p in res.point_pos] == res.point_edge
    assert res.pieces() == [route]


def test_history_breaks_tie_that_hmm_cannot():
    # From edge (0,1) to edge (6,10) there are two 200 m routes: via node 5 or via node 2.
    via5 = path(0, 1, 5, 6, 10)
    via2 = path(0, 1, 2, 6, 10)
    h = HistoryIndex(G, [via5] * 10 + [via2], dmax=2000)
    pts = np.array([G.point_on_edge(E(0, 1), 50.0), G.point_on_edge(E(6, 10), 50.0)])
    l3 = Matcher(G, preset("L3", lam0=3.0, alpha=2.0), h).match(pts)
    assert l3.route == via5
    l1 = Matcher(G, preset("L1"), h).match(pts)
    assert l1.route == via5
    # flip the majority: history now prefers via2
    h2 = HistoryIndex(G, [via2] * 10 + [via5], dmax=2000)
    assert Matcher(G, preset("L3", lam0=3.0, alpha=2.0), h2).match(pts).route == via2


def test_runner_clears_history_cache_per_job():
    from hmm_hist import runner

    via5 = path(0, 1, 5, 6, 10)
    route = path(0, 1, 5, 6, 10, 11)
    pts = [G.point_on_edge(e, off) for e in route for off in (20.0, 60.0)]
    trip = Trip(0, np.array(pts), route=route, point_pos=[i // 2 for i in range(len(pts))])
    hists = {k: HistoryIndex(G, [via5] * 3, dmax=2000) for k in ("d=1", "d=2")}
    cfg = preset("L1")
    runner._init(G, hists, [cfg])
    first = runner._work((trip, ("d", 1), [cfg.name]))
    assert hists["d=1"]._cache and not hists["d=2"]._cache
    runner._work((trip, ("d", 2), [cfg.name]))
    assert hists["d=2"]._cache and not hists["d=1"]._cache
    assert runner._work((trip, ("d", 1), [cfg.name]))[0][0]["len_f"] == first[0][0]["len_f"]


def test_l0_equals_tsp_without_history():
    h = HistoryIndex(G, [], dmax=2000)
    pts = np.array([G.point_on_edge(E(0, 1), 50.0), G.point_on_edge(E(6, 10), 50.0)])
    r0 = Matcher(G, preset("L0"), h).match(pts).route
    rt = Matcher(G, preset("T-SP")).match(pts).route
    assert r0 == rt


def test_lattice_break_is_reported():
    pts = np.array(
        [G.point_on_edge(E(0, 1), 50.0), [5000.0, 5000.0], G.point_on_edge(E(14, 15), 50.0)]
    )
    m = Matcher(G, preset("T-SP"))
    m.cfg.route_factor, m.cfg.route_extra = 1.0, 0.0  # make the long gap infeasible
    res = m.match(pts)
    assert res.n_no_candidate == 1
    assert res.n_segments == 2 and res.broken
    assert len(res.pieces()) == 2 and all(G.is_contiguous(p) for p in res.pieces())


# ------------------------------------------------------------------------- metrics
def test_metrics_hand_values():
    gt = path(0, 1, 2, 3)
    pred = path(0, 1, 5, 6, 2, 3)
    p, r, f = length_prf(G, pred, gt)
    assert p == pytest.approx(2 / 5) and r == pytest.approx(2 / 3)
    assert edge_prf(pred, gt) == pytest.approx((2 / 5, 2 / 3, 2 * (0.4 * 2 / 3) / (0.4 + 2 / 3)))
    assert route_mismatch_fraction(G, pred, gt) == pytest.approx((100 + 300) / 300)
    assert length_prf(G, gt, gt) == (1.0, 1.0, 1.0)


# ------------------------------------------------------------------------- data
def test_sparsify_and_lock(monkeypatch, tmp_path):
    tr = Trip(0, np.zeros((10, 2)), point_pos=list(range(10)))
    s = sparsify_every(tr, 4)
    assert s.meta["kept_idx"] == [0, 4, 8, 9] and s.point_pos == [0, 4, 8, 9]
    monkeypatch.delenv("HMM_HIST_CONFIRM", raising=False)
    with pytest.raises(SplitLockedError):
        unlock_test(None)
    monkeypatch.setenv("HMM_HIST_CONFIRM", "1")
    assert unlock_test(None) is None
    with pytest.raises(SplitLockedError):
        unlock_test(tmp_path / "missing.md")
    f = tmp_path / "prereg.md"
    f.write_text("x")
    assert len(unlock_test(f)) == 64


def test_test_range_requires_prereg(monkeypatch):
    monkeypatch.delenv("HMM_HIST_CONFIRM", raising=False)
    monkeypatch.delenv("HMM_DATASET", raising=False)  # Porto test month
    with pytest.raises(SplitLockedError):
        unlock_test_range("2014-06-01", "2014-07-01", None)
    assert unlock_test_range("2014-05-01", "2014-06-01", None) is None


def test_sparsify_interval_and_uniform_times():
    from hmm_hist.data import sparsify_interval, uniform_times

    t = uniform_times(11, 100.0)
    assert t[0] == 0 and t[-1] == 100 and np.allclose(np.diff(t), 10)
    assert np.allclose(uniform_times(3, None, fallback_dt=9.6), [0, 9.6, 19.2])
    tr = Trip(0, np.zeros((11, 2)), t=t, point_pos=list(range(11)))
    s = sparsify_interval(tr, 30)
    assert s.meta["kept_idx"] == [0, 3, 6, 9, 10]  # every >= 30 s, last point always kept
    assert s.point_pos == [0, 3, 6, 9, 10]


def test_arrow_schema_keeps_list_column_names(tmp_path):
    import pandas as pd
    import pyarrow.parquet as pq

    p = tmp_path / "trips.parquet"
    pd.DataFrame({"trip_id": [1], "t": [[0.0, 10.0]]}).to_parquet(p)
    assert "t" not in pq.ParquetFile(p).schema.names
    assert "t" in pq.ParquetFile(p).schema_arrow.names


def test_coverage_diagnostics():
    via5 = path(0, 1, 5, 6, 10)
    via2 = path(0, 1, 2, 6, 10)
    pts = np.array([G.point_on_edge(E(0, 1), 50.0), G.point_on_edge(E(6, 10), 50.0)])
    # T-SP only offers one of the two equal-length routes; L0 also offers history witnesses.
    h = HistoryIndex(G, [via5] * 3 + [via2] * 3, dmax=2000)
    tsp = Matcher(G, preset("T-SP"))
    l0 = Matcher(G, preset("L0"), h)
    for ref in (via5, via2):
        pos = [0, len(ref) - 1]
        c_l0 = l0.coverage(pts, l0.match(pts), ref, pos)
        assert c_l0 == [dict(k=0, cand_a=True, cand_b=True, conn_hit=True, n_conn=2)]
    hits = [tsp.coverage(pts, tsp.match(pts), r, [0, 3])[0]["conn_hit"] for r in (via5, via2)]
    assert sorted(hits) == [False, True]
    far = Matcher(G, preset("T-SP"))
    res = far.match(pts)
    assert far.coverage(pts, res, path(4, 8, 9, 10), [0, 2])[0]["cand_a"] is False


def test_legacy_greedy_baselines():
    route = path(0, 1, 2, 6, 10, 11)
    pts = np.array([G.point_on_edge(e, off) for e in route for off in (20.0, 60.0)])
    res = Matcher(G, preset("GREEDY-SP")).match(pts)
    assert res.route == route and res.n_segments == 1  # heading picks the right direction
    assert all(len(c) == 1 for c in res.cands)  # one edge per point
    # sparse: EFM chain follows history when support is enough, else shortest path
    via5 = path(0, 1, 5, 6, 10)
    via2 = path(0, 1, 2, 6, 10)
    h = HistoryIndex(G, [via5] * 10 + [via2], dmax=2000)
    two = np.array([G.point_on_edge(E(0, 1), 50.0), G.point_on_edge(E(6, 10), 50.0)])
    assert Matcher(G, preset("EFM-OLD"), h).match(two).route == via5
    low = Matcher(G, preset("EFM-OLD", min_support=20), h).match(two).route
    assert low == Matcher(G, preset("GREEDY-SP")).match(two).route
    with pytest.raises(KeyError):
        preset("L3", not_a_field=1)


def test_k_node_paths_stale_cached_ball_at_budget_edge():
    # from_node caches by round(limit, 1). A ball cached for 299.96 m is reused for 300.04 m
    # and misses node 3 (exactly 300 m from node 0); this used to raise NodeNotFound.
    r = Router(G)
    r.k_shortest(Candidate(E(0, 1), 50.0, 0, 50, 0), Candidate(E(1, 2), 50.0, 0, 150, 0), 2, 2000)
    r.from_node(0, 299.96)
    paths = r._k_node_paths(0, 3, 2, 300.04)
    assert paths and paths[0] == [0, 1, 2, 3]
    fresh = Router(G)
    fresh.k_shortest(
        Candidate(E(0, 1), 50.0, 0, 50, 0), Candidate(E(1, 2), 50.0, 0, 150, 0), 2, 2000
    )
    assert fresh._k_node_paths(0, 3, 2, 300.04) == paths
