"""FP-Matching baseline (FP-M): the forest against the paper, the scalable index against the
forest, complement, weights, dynamic programming, end-to-end behaviour, integration.

Test ids (T1.1 ... T7.3) number the checks of the re-implementation.
"""

import importlib.util
import itertools
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from hmm_hist.baselines.fp_forest import FpForest, FpIndex, fp_index_for
from hmm_hist.baselines.fp_matching import (
    FpMatcher,
    edge_weight,
    find_best_path,
    gauss_w,
    pair_weight,
    path_score,
)
from hmm_hist.candidates import find_candidates
from hmm_hist.graph import RoadGraph, grid_graph
from hmm_hist.history import HistoryIndex
from hmm_hist.matcher import Matcher, preset
from hmm_hist.metrics import length_prf
from hmm_hist.runner import run_experiment
from hmm_hist.synth import SynthConfig, SyntheticCity

ROOT = Path(__file__).resolve().parents[1]
G = grid_graph(4, 4, 100.0)  # node id = j*4 + i at (100 i, 100 j)
LEN = {i: 100.0 for i in range(100)}  # edge lengths for forests over abstract segment ids


def E(u, v):
    e = G.edge_between(u, v)
    assert e is not None
    return e


def path(*nodes):
    return [E(a, b) for a, b in zip(nodes[:-1], nodes[1:], strict=False)]


def mid(u, v):
    return G.point_on_edge(E(u, v), 50.0)


def index(routes, graph=G):
    return FpIndex(HistoryIndex(graph, routes, dmax=1e9))


def fpm(routes, graph=G, **kw):
    return FpMatcher(graph, preset("FP-M", **kw), index(routes, graph))


def depth(node):
    return 1 + max((depth(c) for c in node.children.values()), default=0)


# ------------------------------------------------------------ T1 explicit forest vs paper
def test_t1_1_single_route_counters_are_one():
    f = FpForest([[1, 2, 3, 4, 5, 6, 7]])
    assert sorted(f.trees) == [1, 2, 3, 4, 5, 6, 7]
    node = f.trees[1].root
    assert node.counter == 1
    for s in (2, 3, 4, 5, 6, 7):
        node = node.children[s]
        assert node.counter == 1
    for k in range(1, 8):  # tree rooted at k holds the suffix k..7 in full (no depth cap)
        assert depth(f.trees[k].root) == 8 - k


def test_t1_2_shared_prefix_counts_add_up():
    f = FpForest([[1, 2, 3], [1, 2, 4]])
    r = f.trees[1].root
    assert r.counter == 2 and r.children[2].counter == 2
    assert r.children[2].children[3].counter == 1 and r.children[2].children[4].counter == 1


def test_t1_3_one_insertion_per_suffix():
    assert FpForest([[1, 2, 3, 4, 5]]).n_insertions == 5
    assert FpForest([[1, 2, 3], [4, 5]]).n_insertions == 5
    assert FpForest([[1, 2, 3, 4, 5]]).n_nodes == 5 * 6 // 2  # k(k+1)/2, not O(k)


def test_t1_4_getfreq_sums_nodes_on_different_branches():
    # like Fig. 3: tree 1 has three different nodes labelled 5
    f = FpForest([[1, 2, 5], [1, 3, 5], [1, 2, 3, 5], [2, 3], [3, 5]])
    assert len(f.trees[1].index[5]) == 3
    assert f.get_freq(1, 5) == 3


def test_t1_5_getfreq_counts_any_depth():
    f = FpForest([[1, 2, 3, 4, 5, 6, 7]])
    assert f.get_freq(1, 2) == 1
    assert f.get_freq(1, 3) == 1  # the old repo gave 0 (direct children only)
    assert f.get_freq(1, 7) == 1
    assert f.get_freq(3, 4) == 1  # the old repo gave 9


def test_t1_6_getfreq_is_directed_and_zero_when_unseen():
    f = FpForest([[1, 2, 3]])
    assert f.get_freq(3, 1) == 0
    assert f.get_freq(1, 9) == 0
    assert f.get_freq(9, 1) == 0
    assert f.freq(9, 9) == 0


def test_t1_7_loops_count_per_occurrence_and_p2():
    f = FpForest([[1, 2, 1, 3]])
    assert f.get_freq(1, 3) == 2  # both occurrences of 1 are followed by 3
    assert f.get_freq(1, 1) == 1  # raw Alg. 4: only the loop
    assert f.freq(1, 1) == 2  # P2: root counter = passes through segment 1


def test_t1_8_tree_dictionary_and_parent_pointers():
    f = FpForest([[1, 2, 5], [1, 3, 5], [1, 2, 3, 5]])
    for sid, tree in f.trees.items():
        assert tree.root.sid == sid and tree.root.parent is None
        for key, nodes in tree.index.items():
            for n in nodes:
                assert n.sid == key
                cur = n
                while cur.parent is not None:
                    assert cur.parent.children[cur.sid] is cur
                    cur = cur.parent
                assert cur is tree.root
    assert sorted(p for _, p in f.paths(1, 5)) == [(1, 2, 3, 5), (1, 2, 5), (1, 3, 5)]


# ------------------------------------------------------- T2 scalable index == forest
ROUTES = st.lists(st.lists(st.integers(0, 5), min_size=1, max_size=12), min_size=1, max_size=30)


def direct_freq(routes, a, b):
    return sum(
        1
        for r in routes
        for i in range(len(r))
        for j in range(i + 1, len(r))
        if r[i] == a and r[j] == b
    )


def direct_paths(routes, a, b):
    c = Counter(
        tuple(r[i : j + 1])
        for r in routes
        for i in range(len(r))
        for j in range(i + 1, len(r))
        if r[i] == a and r[j] == b
    )
    return sorted((n, p) for p, n in c.items())


@settings(max_examples=60, deadline=None)
@given(ROUTES)
def test_t2_1_index_freq_equals_forest(routes):
    forest, idx = FpForest(routes, G.edge_len), index(routes)
    for a, b in itertools.product(range(7), repeat=2):
        assert idx.get_freq(a, b) == forest.get_freq(a, b), (a, b)
        assert idx.freq(a, b) == forest.freq(a, b), (a, b)


@settings(max_examples=60, deadline=None)
@given(ROUTES)
def test_t2_2_index_best_path_equals_forest(routes):
    forest, idx = FpForest(routes, G.edge_len), index(routes)
    for a, b in itertools.product(range(7), repeat=2):
        assert sorted(idx.paths(a, b)) == sorted(forest.paths(a, b)), (a, b)
        assert idx.best_path(a, b) == forest.best_path(a, b), (a, b)


@settings(max_examples=60, deadline=None)
@given(ROUTES)
def test_t2_3_both_equal_direct_counting(routes):
    forest, idx = FpForest(routes, G.edge_len), index(routes)
    for a, b in itertools.product(range(6), repeat=2):
        assert idx.get_freq(a, b) == forest.get_freq(a, b) == direct_freq(routes, a, b)
        assert sorted(idx.paths(a, b)) == direct_paths(routes, a, b)


def test_t2_4_clearing_the_cache_changes_nothing():
    routes = [[0, 1, 2, 3], [0, 2, 3], [1, 2, 0, 3], [0, 1, 2, 3]]
    idx = index(routes)
    pairs = list(itertools.product(range(4), repeat=2))
    first = [(idx.freq(a, b), idx.best_path(a, b)) for a, b in pairs]
    idx.clear()
    assert [(idx.freq(a, b), idx.best_path(a, b)) for a, b in pairs] == first
    idx.cache_limit = 1  # emptied on almost every call
    assert [(idx.freq(a, b), idx.best_path(a, b)) for a, b in pairs] == first


def test_t2_5_differs_from_efm_history_where_intended():
    a, x, b = E(0, 1), E(1, 2), E(2, 3)
    twice = [[a, x, b, a, x, b]]
    assert HistoryIndex(G, twice, dmax=1e9).query(a, b).N == 1  # EFM+: once per trip
    assert index(twice).get_freq(a, b) == 3  # FP: (0,2), (0,5), (3,5)
    h = HistoryIndex(G, [[a, x, b]], dmax=50.0)
    assert h.query(a, b).N == 0  # EFM+: inner 100 m > dmax
    assert FpIndex(h).get_freq(a, b) == 1  # FP: no distance limit
    assert fp_index_for(h) is fp_index_for(h) and fp_index_for(h).h is h


# --------------------------------------------------------------------- T3 complement
VIA2, VIA5 = path(0, 1, 2, 6, 7), path(0, 1, 5, 6, 7)  # two 400 m routes (0,1) -> (6,7)


def cand(u, v):
    x, y = mid(u, v)
    return next(c for c in find_candidates(G, x, y, 50, 8) if c.edge == E(u, v))


def test_t3_1_most_frequent_history_path():
    m = fpm([VIA2] * 3 + [VIA5])
    c = m.complement(cand(0, 1), cand(6, 7), 2000)
    assert list(c.edges) == VIA2 and c.sources == {"fp"}
    m = fpm([VIA5] * 3 + [VIA2])
    assert list(m.complement(cand(0, 1), cand(6, 7), 2000).edges) == VIA5


def test_t3_2_tie_rule_p3():
    m = fpm([VIA2, VIA5])  # same count, same metres -> smaller edge tuple
    assert m.complement(cand(0, 1), cand(6, 7), 2000).edges == min(tuple(VIA2), tuple(VIA5))
    f = FpForest([[1, 2, 9], [1, 3, 4, 9]], {1: 100, 2: 500, 3: 100, 4: 100, 9: 100})
    assert f.best_path(1, 9) == (1, 3, 4, 9)  # same count: fewer metres wins over fewer edges


def line_with_detour():
    # nodes 0..5 on a line every 100 m; node 6 off the line gives a 2-edge, 670 m detour 1->6->4
    xy = [(i * 100.0, 0.0) for i in range(6)] + [(250.0, 300.0)]
    us = [0, 1, 2, 3, 4, 1, 6]
    vs = [1, 2, 3, 4, 5, 6, 4]
    return RoadGraph(np.array(xy), np.array(us), np.array(vs))


def test_t3_3_no_history_falls_back_to_shortest_path_in_metres():
    g = line_with_detour()
    m = FpMatcher(g, preset("FP-M"), index([], g))
    a = find_candidates(g, 50.0, 0.0, 50, 4)[0]
    b = find_candidates(g, 450.0, 0.0, 50, 4)[0]
    c = m.complement(a, b, 5000)
    assert c.sources == {"sp"}
    assert c.edges == (0, 1, 2, 3, 4)  # 3 inner edges, 300 m; the hop-shortest detour is 670 m
    assert c.length == pytest.approx(400.0)


def two_islands():
    xy = [(0.0, 0.0), (100.0, 0.0), (200.0, 0.0), (0.0, 500.0), (100.0, 500.0), (200.0, 500.0)]
    return RoadGraph(np.array(xy), np.array([0, 1, 3, 4]), np.array([1, 2, 4, 5]))


def test_t3_4_unreachable_cuts_the_route_p4():
    g = two_islands()
    m = FpMatcher(g, preset("FP-M"), index([], g))
    res = m.match(np.array([(50.0, 0.0), (150.0, 0.0), (50.0, 500.0), (150.0, 500.0)]))
    assert res.n_segments == 2 and res.broken
    assert res.pieces() == [[0, 1], [2, 3]]
    assert all(g.is_contiguous(p) for p in res.pieces())


# ------------------------------------------------------------------------ T4 weights
def test_t4_1_gauss_density():
    assert gauss_w(0.0, 10.0) == pytest.approx(1 / (math.sqrt(2 * math.pi) * 10))
    assert gauss_w(10.0, 10.0) == pytest.approx(0.0241970725)
    assert gauss_w(20.0, 10.0) == pytest.approx(0.0053990967)
    assert gauss_w(15.0, 10.0, mu=5.0) == pytest.approx(gauss_w(10.0, 10.0))


def test_t4_2_beta_one_is_harmonic_mean():
    assert pair_weight(0.2, 0.6, 1.0) == pytest.approx(2 * 0.2 * 0.6 / (0.2 + 0.6))


def test_t4_3_beta_limits_follow_eq2():
    wa, wb = 0.2, 0.6
    assert pair_weight(wa, wb, 0.0) == pytest.approx(wa)  # (1+0) wa wb / wb
    assert pair_weight(wa, wb, 1e9) == pytest.approx(wb, rel=1e-6)  # beta wa wb / (beta wa)
    assert pair_weight(wa, wb, 0.5) == pytest.approx(1.5 * 0.12 / 0.7)
    assert pair_weight(0.0, 0.0, 1.0) == 0.0


def test_t4_4_zero_frequency_kills_the_edge():
    assert edge_weight(gauss_w(0.0, 5.0), gauss_w(0.0, 5.0), 1.0, 0) == 0.0


def test_t4_5_weight_is_proportional_to_frequency():
    w1 = edge_weight(0.2, 0.6, 0.5, 7)
    assert edge_weight(0.2, 0.6, 0.5, 14) == pytest.approx(2 * w1)


# ------------------------------------------------------------ T5 dynamic programming
def brute(layers, freq, beta):
    best = None
    for choice in itertools.product(*(range(len(x)) for x in layers)):
        key = path_score(layers, choice, freq, beta)
        if best is None or key > best:
            best = key
    return best


@pytest.mark.parametrize("seed", range(25))
def test_t5_1_dp_equals_exhaustive_search(seed):
    rng = np.random.default_rng(seed)
    layers = [
        [
            (int(rng.integers(0, 8)), float(rng.uniform(0.01, 0.1)))
            for _ in range(rng.integers(1, 5))
        ]
        for _ in range(rng.integers(1, 6))
    ]
    table = rng.integers(0, 4, (8, 8))  # many zeros, many ties

    def freq(a, b):
        return int(table[a, b])

    beta = float(rng.choice([0.25, 1.0, 2.0]))
    choice = find_best_path(layers, freq, beta)
    assert len(choice) == len(layers)
    assert path_score(layers, choice, freq, beta) == pytest.approx(brute(layers, freq, beta))


def test_t5_2_objective_is_a_sum_not_a_product():
    layers = [[(1, 0.1)], [(2, 0.1), (3, 0.1)], [(4, 0.1)]]
    table = {(1, 2): 100, (2, 4): 0, (1, 3): 2, (3, 4): 2}  # via 2: sum large, product 0

    def freq(a, b):
        return table.get((a, b), 0)

    assert find_best_path(layers, freq, 1.0) == [0, 0, 0]


def test_t5_3_all_zero_frequency_is_deterministic_p1():
    layers = [[(7, 0.02), (3, 0.05)], [(9, 0.04), (2, 0.04), (5, 0.01)], [(8, 0.03), (1, 0.03)]]

    def zero(a, b):
        return 0

    first = find_best_path(layers, zero, 1.0)
    assert first == [1, 1, 1]  # largest W per point; equal W -> smaller segment id
    assert find_best_path(layers, zero, 1.0) == first


def test_t5_4_point_without_candidates_is_skipped():
    route = path(0, 1, 2, 3)
    m = fpm([route] * 3)
    pts = np.array([mid(0, 1), (150.0, 1000.0), mid(1, 2), mid(2, 3)])
    res = m.match(pts)
    assert res.n_no_candidate == 1
    assert res.point_edge[1] is None and res.point_pos[1] is None
    assert res.route == route


def test_t5_5_one_point_and_same_segment():
    m = fpm([path(0, 1, 2)] * 2)
    one = m.match(np.array([mid(0, 1)]))
    assert one.route == [E(0, 1)] and one.n_segments == 1 and one.gaps == []
    two = m.match(np.array([G.point_on_edge(E(0, 1), 20.0), G.point_on_edge(E(0, 1), 80.0)]))
    assert two.route == [E(0, 1)] and two.n_segments == 1
    assert m.match(np.zeros((0, 2))).failed


# ---------------------------------------------------------------- T6 end-to-end behaviour
def test_t6_1_recovers_a_noise_free_route():
    route = path(0, 1, 2, 3, 7, 11, 15)
    m = fpm([route] * 5)
    dense = np.array([G.point_on_edge(e, 50.0) for e in route])
    assert m.match(dense).route == route
    assert m.match(dense[[0, 2, 4, 5]]).route == route  # sparse: gaps filled from history
    assert m.match(dense[[0, 3, 5]]).route == route


def test_t6_2_history_breaks_a_tie_and_follows_the_majority():
    pts = np.array([mid(0, 1), mid(6, 7)])
    assert fpm([VIA5] * 10 + [VIA2]).match(pts).route == VIA5
    assert fpm([VIA2] * 10 + [VIA5]).match(pts).route == VIA2


def test_t6_3_empty_history_still_returns_a_connected_route():
    pts = np.array([mid(0, 1), mid(6, 7), mid(11, 15)])
    res = fpm([]).match(pts)
    assert res.n_segments == 1 and G.is_contiguous(res.route)
    assert [g.conn.sources for g in res.gaps] == [{"sp"}, {"sp"}]
    assert all(g.N == 0 for g in res.gaps)


def test_t6_4_history_does_not_hurt_on_the_tie_case():
    pts = np.array([mid(0, 1), mid(6, 7)])
    f_none = length_prf(G, fpm([]).match(pts).route, VIA5)[2]
    f_hist = length_prf(G, fpm([VIA5] * 10 + [VIA2]).match(pts).route, VIA5)[2]
    assert f_hist == pytest.approx(1.0) and f_hist >= f_none


# ------------------------------------------------------------------------ T7 integration
def test_t7_1_runs_through_the_runner(tmp_path):
    city = SyntheticCity(SynthConfig(nx=6, ny=6), seed=1)
    hist = HistoryIndex(city.graph, [t.route for t in city.trips(80)], dmax=2000)
    dev = city.trips(6, start_id=1000)
    methods = [preset("T-SP"), preset("FP-M")]
    df_t, df_g = run_experiment(city.graph, hist, dev, methods, [("d", 4)], tmp_path, {}, 1)
    fp = df_t[df_t.method == "FP-M"]
    assert len(fp) == 6 and not fp.failed.any()
    for col in ("len_p", "len_r", "len_f", "edge_f", "rmf", "n_segments", "n_no_cand", "seconds"):
        assert col in df_t.columns
    for col in ("stratum", "N", "correct", "gap_f", "conn_src", "cand_a", "conn_hit", "n_conn"):
        assert col in df_g.columns
    assert set(df_g[df_g.method == "FP-M"].conn_src) <= {"fp", "sp", "adj", "same", ""}
    assert fp.len_f.mean() > 0.6  # sanity only: far above a broken implementation
    assert (tmp_path / "manifest.json").exists()


def test_t7_2_tuning_grid_has_the_shared_budget():
    spec = importlib.util.spec_from_file_location("tune_real", ROOT / "scripts" / "tune_real.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfgs = mod.configs("FP-M", mod.GRIDS["FP-M"], {"sigma": 10.0, "beta": 100.0})
    assert len(cfgs) == mod.BUDGET == 24
    assert len({c.name for c in cfgs}) == 24
    assert {c.decoder for c in cfgs} == {"fp"}
    assert {(c.score.sigma, c.fp_beta, c.max_cands) for c in cfgs} == set(
        itertools.product([5, 10, 20], [0.25, 0.5, 1, 2], [3, 6])
    )


def test_t7_3_fp_m_only_sees_the_history_it_is_given():
    # FP-M has no data path of its own: it needs a HistoryIndex (which is loaded through the
    # split lock like every other method's) and reads nothing but that object's arrays.
    cfg = preset("FP-M")
    assert cfg.uses_history
    with pytest.raises(ValueError):
        Matcher(G, cfg, None)
    h = HistoryIndex(G, [VIA2], dmax=2000)
    m = Matcher(G, cfg, h)
    assert m.fpm.fp is fp_index_for(h) and m.fpm.fp.h is h
    assert m.match(np.array([mid(0, 1), mid(6, 7)])).route == VIA2
