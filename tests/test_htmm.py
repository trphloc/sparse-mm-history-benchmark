"""Tests of the HTMM baseline (Li, Zhang, Gao, Sensors 2022), preset ``HTMM``.

T1 meta paths (Eq. 1-2), T2 historical path index, T3 local path selection (Eq. 3-7),
T4 observation / transition (Eq. 8-11), T5 end to end, T6 integration.
"""

import importlib.util
import itertools
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from hmm_hist.baselines.htmm import (
    HpIndex,
    HtmmMatcher,
    estimated_time,
    frequency,
    heading_angle,
    hp_index_for,
    observation_logp,
    path_scores,
    time_similarity,
    transition_logp,
)
from hmm_hist.baselines.htmm_times import meta_path_times, travel_times
from hmm_hist.candidates import find_candidates
from hmm_hist.graph import grid_graph
from hmm_hist.history import HistoryIndex
from hmm_hist.matcher import Matcher, preset
from hmm_hist.realdata import history_times, load_history, times_path
from hmm_hist.runner import run_experiment
from hmm_hist.synth import SynthConfig, SyntheticCity

ROOT = Path(__file__).resolve().parents[1]
G = grid_graph(4, 4, 100.0)  # node id = j*4 + i at (100 i, 100 j)


def E(u, v):
    e = G.edge_between(u, v)
    assert e is not None
    return e


def path(*nodes):
    return [E(a, b) for a, b in zip(nodes[:-1], nodes[1:], strict=False)]


def at(u, v, off):
    return G.point_on_edge(E(u, v), off)


def mid(u, v):
    return at(u, v, 50.0)


def cand(u, v, off=50.0):
    e = E(u, v)
    return next(c for c in find_candidates(G, *at(u, v, off), 30.0, 6) if c.edge == e)


def hist(routes, times=None, graph=G):
    if times is None:  # 10 s on every segment
        times = [[10.0] * len(r) for r in routes]
    return HistoryIndex(graph, routes, dmax=1e9, times=times)


def htmm(routes, times=None, **kw):
    return HtmmMatcher(G, preset("HTMM", **kw), HpIndex(hist(routes, times)))


VIA5 = path(0, 1, 5, 6, 7)  # 0-1, 1-5, 5-6, 6-7
VIA2 = path(0, 1, 2, 6, 7)  # 0-1, 1-2, 2-6, 6-7


# ------------------------------------------------------------------- T1 meta paths
def test_t1_1_adjacent_segments_eq1():
    # points 70 m into 0-1 (t=0) and 30 m into 1-2 (t=12): 30 m then 30 m at constant speed
    route = path(0, 1, 2)
    xy = [at(0, 1, 70.0), at(1, 2, 30.0)]
    enter, leave = meta_path_times(G, route, [0], [0, 1], xy, [0.0, 12.0])
    assert leave[0] == pytest.approx(0 + 12 * 30 / 60)  # Eq. 1
    assert enter[1] == leave[0]
    assert (enter[0], leave[1]) == (0.0, 12.0)  # first / last GPS time


def test_t1_2_segments_in_between_eq2():
    # 50 m into 0-1 (t=100) to 50 m into 2-3 (t=140): 50 + 100 + 50 = 200 m in 40 s
    route = path(0, 1, 2, 3)
    xy = [mid(0, 1), mid(2, 3)]
    enter, leave = meta_path_times(G, route, [0], [0, 2], xy, [100.0, 140.0])
    assert leave.tolist() == pytest.approx([110.0, 130.0, 140.0])  # Eq. 2
    assert enter.tolist() == pytest.approx([100.0, 110.0, 130.0])
    tt = travel_times(G, route, [0], [0, 2], xy, [100.0, 140.0])
    assert tt.tolist() == pytest.approx([10.0, 20.0, 10.0])


def test_t1_3_points_on_one_segment_use_the_next_segment_point():
    # situation 3: two points on 0-1; its leave time comes from the last of them and the
    # first point on another segment (50 m in 10 s -> boundary 5 s after t=20)
    route = path(0, 1, 2)
    xy = [at(0, 1, 10.0), at(0, 1, 50.0), at(1, 2, 50.0)]
    enter, leave = meta_path_times(G, route, [0], [0, 0, 1], xy, [0.0, 20.0, 30.0])
    assert leave[0] == pytest.approx(25.0)
    assert enter[1] == pytest.approx(25.0)


def test_t1_4_backward_noise_never_decreases_distance():
    route = path(0, 1, 2)
    xy = [at(0, 1, 60.0), at(0, 1, 40.0), at(1, 2, 60.0)]  # second point behind the first
    enter, leave = meta_path_times(G, route, [0], [0, 0, 1], xy, [0.0, 10.0, 20.0])
    assert leave[0] == pytest.approx(10 + 10 * 40 / 100)  # from (60 m, t=10) to (160 m, t=20)
    assert (np.diff(np.r_[enter, leave[-1]]) >= 0).all()


def test_t1_5_broken_route_and_unmatched_points():
    # two connected pieces; the middle point has no candidate
    route = path(0, 1, 2) + path(8, 9, 10)
    xy = [mid(0, 1), (0.0, 999.0), mid(1, 2), mid(8, 9), mid(9, 10)]
    tt = travel_times(G, route, [0, 2], [0, -1, 1, 2, 3], xy, [0.0, 5.0, 10.0, 50.0, 70.0])
    assert tt.tolist() == pytest.approx([5.0, 5.0, 10.0, 10.0])
    # a piece with a single matched point has no times
    tt = travel_times(G, path(0, 1, 2), [0], [0, -1], [mid(0, 1), (0.0, 999.0)], [0.0, 9.0])
    assert np.isnan(tt).all()


# -------------------------------------------------------- T2 historical path index
def direct(routes, times, a, b):
    """Distinct contiguous sub-routes a ... b: occurrences and per-segment time lists."""
    out = defaultdict(list)
    for r, tt in zip(routes, times, strict=True):
        for i, ei in enumerate(r):
            if ei != a:
                continue
            for j in range(i + 1, len(r)):
                if r[j] == b:
                    out[tuple(r[i : j + 1])].append(tt[i : j + 1])
    return out


def as_dict(hp, pp):
    e = hp.h.edges
    return {
        tuple(e[pp.start[k] : pp.start[k] + pp.n[k]].tolist()): (int(pp.count[k]), pp.times(k))
        for k in range(len(pp))
    }


routes_st = st.lists(st.lists(st.integers(0, 5), min_size=2, max_size=9), min_size=1, max_size=8)


@settings(max_examples=150, deadline=None)
@given(routes_st, st.integers(0, 5), st.integers(0, 5), st.randoms(use_true_random=False))
def test_t2_1_index_equals_direct_counting(routes, a, b, rnd):
    times = [[float(rnd.randint(1, 30)) for _ in r] for r in routes]
    hp = HpIndex(HistoryIndex(G, routes, dmax=1e9, times=times))
    got, want = as_dict(hp, hp.paths(a, b)), direct(routes, times, a, b)
    assert set(got) == set(want)
    for p, occ in want.items():
        assert got[p][0] == len(occ)
        assert got[p][1].tolist() == pytest.approx(np.mean(occ, axis=0).tolist())


def test_t2_2_paper_example_figure_4():
    # P1->7, P1->5, P2->7, P2->6 over segments e1..e7 (ids 1..7): paths between e2 and e7
    routes = [[1, 2, 4, 6, 7], [1, 2, 3, 5], [2, 3, 5, 7], [2, 4, 6]]
    hp = HpIndex(hist(routes))
    assert set(as_dict(hp, hp.paths(2, 7))) == {(2, 3, 5, 7), (2, 4, 6, 7)}
    assert hp.paths(7, 2) is hp.paths(5, 1)  # nothing in that direction
    assert len(hp.paths(7, 2)) == 0 and hp.paths(7, 2).total == 0


def test_t2_3_count_is_the_counter_of_the_last_node():
    # c_s^k: 3 routes pass a ... b by VIA5, 1 by VIA2; a longer route counts as well
    routes = [VIA5] * 2 + [VIA2] + [VIA5 + path(7, 11)]
    hp = HpIndex(hist(routes))
    got = as_dict(hp, hp.paths(VIA5[0], VIA5[-1]))
    assert {p: c for p, (c, _) in got.items()} == {tuple(VIA5): 3, tuple(VIA2): 1}
    assert hp.paths(VIA5[0], VIA5[-1]).total == 4


def test_t2_4_cache_and_sharing():
    h = hist([VIA5, VIA2])
    hp = hp_index_for(h)
    assert hp_index_for(h) is hp
    first = as_dict(hp, hp.paths(VIA5[0], VIA5[-1]))
    hp.clear()
    again = as_dict(hp, hp.paths(VIA5[0], VIA5[-1]))
    assert {p: c for p, (c, _) in first.items()} == {p: c for p, (c, _) in again.items()}


def test_t2_5_needs_travel_times():
    with pytest.raises(ValueError, match="travel time"):
        HpIndex(HistoryIndex(G, [VIA5], dmax=1e9))
    with pytest.raises(ValueError):
        HistoryIndex(G, [VIA5], dmax=1e9, times=[[1.0, 2.0]])  # one time per edge


# ------------------------------------------------------ T3 local path selection
def test_t3_1_estimated_time_eq3_eq4():
    # VIA5 driven twice: per-segment times (10, 20, 30, 40) and (30, 40, 50, 60)
    hp = HpIndex(hist([VIA5, VIA5], [[10, 20, 30, 40], [30, 40, 50, 60]]))
    pp = hp.paths(VIA5[0], VIA5[-1])
    assert pp.times(0).tolist() == pytest.approx([20, 30, 40, 50])  # Eq. 3: mean per segment
    # candidate points 25 m into the first and 75 m into the last segment (H2):
    # 0.75 * 20 + (30 + 40) + 0.75 * 50
    assert estimated_time(pp, 0.75, 0.75).tolist() == pytest.approx([122.5])


def test_t3_2_time_similarity_eq5():
    est = np.array([50.0, 100.0, 150.0])
    assert time_similarity(100.0, est).tolist() == pytest.approx([0.5, 0.0, -0.5])  # as printed
    assert time_similarity(100.0, est, "abs").tolist() == pytest.approx([0.5, 1.0, 0.5])
    assert time_similarity(None, est).tolist() == [0.0, 0.0, 0.0]  # H4
    assert time_similarity(0.0, est).tolist() == [0.0, 0.0, 0.0]


def test_t3_3_frequency_eq6_and_score_eq7():
    hp = HpIndex(hist([VIA5] * 3 + [VIA2], [[10] * 4] * 3 + [[5] * 4]))
    pp = hp.paths(VIA5[0], VIA5[-1])
    k5 = list(as_dict(hp, pp)).index(tuple(VIA5))
    f = frequency(pp)
    assert f[k5] == pytest.approx(0.75) and f.sum() == pytest.approx(1.0)
    # full first and last segments, dt = 40: est = 40 (VIA5) and 20 (VIA2)
    s = path_scores(pp, 1.0, 1.0, 40.0, 0.5)
    assert s[k5] == pytest.approx(0.5 * 0.0 + 0.5 * 0.75)
    assert s[1 - k5] == pytest.approx(0.5 * 0.5 + 0.5 * 0.25)


def test_t3_4_no_history_uses_the_shortest_path():
    m = htmm([])
    c = m.local_path(cand(0, 1), cand(6, 7), 1000.0, 60.0)
    assert c.sources == {"sp"} and c.score == 0.0
    assert G.is_contiguous(c.edges) and len(c.edges) == 4
    assert m.local_path(cand(0, 1), cand(6, 7), 150.0, 60.0) is None  # beyond the shared limit


def test_t3_5_one_historical_path_is_the_local_path():
    detour = path(0, 1, 5, 9, 10, 6, 7)  # 500 m between the points; the shortest path is 300 m
    m = htmm([detour])
    c = m.local_path(cand(0, 1), cand(6, 7), 300.0, 60.0)  # history paths have no limit
    assert c.sources == {"hp"} and c.edges == tuple(detour)
    c = htmm([detour], htmm_limit_hist=True).local_path(cand(0, 1), cand(6, 7), 300.0, 60.0)
    assert c.sources == {"sp"} and len(c.edges) == 4


def test_t3_6_frequency_decides_without_the_time_term():
    m = htmm([VIA5] * 5 + [VIA2], htmm_w_time=0.0)
    assert m.local_path(cand(0, 1), cand(6, 7), 1000.0, 60.0).edges == tuple(VIA5)
    m = htmm([VIA2] * 5 + [VIA5], htmm_w_time=0.0)
    assert m.local_path(cand(0, 1), cand(6, 7), 1000.0, 60.0).edges == tuple(VIA2)


def test_t3_7_time_term_can_overrule_frequency():
    # VIA5 is frequent but slow (100 s per segment), VIA2 rare and fast (5 s per segment)
    routes, times = [VIA5] * 3 + [VIA2], [[100.0] * 4] * 3 + [[5.0] * 4]
    a, b = cand(0, 1), cand(6, 7)
    assert htmm(routes, times, htmm_w_time=0.0).local_path(a, b, 1e3, 20.0).edges == tuple(VIA5)
    assert htmm(routes, times, htmm_w_time=0.75).local_path(a, b, 1e3, 20.0).edges == tuple(VIA2)
    # "abs" rewards the travel time closest to dt instead: dt = 300 s is close to VIA5
    m = htmm(routes, times, htmm_w_time=0.75, htmm_time_sim="abs")
    assert m.local_path(a, b, 1e3, 300.0).edges == tuple(VIA5)


def test_t3_8_tie_rule_h9():
    # same count, same times, same metres: the smaller edge tuple wins
    a, b = cand(0, 1), cand(6, 7)
    want = min(tuple(VIA5), tuple(VIA2))
    assert htmm([VIA5, VIA2]).local_path(a, b, 1e3, 60.0).edges == want
    assert htmm([VIA2, VIA5]).local_path(a, b, 1e3, 60.0).edges == want


def test_t3_9_same_and_adjacent_segments_h10():
    m = htmm([VIA5] * 3)
    c = m.local_path(cand(0, 1, 20.0), cand(0, 1, 80.0), 1e3, 30.0)
    assert c.edges == (E(0, 1),) and c.sources == {"same"} and c.length == pytest.approx(60.0)
    c = m.local_path(cand(0, 1), cand(1, 5), 1e3, 30.0)
    assert c.edges == (E(0, 1), E(1, 5)) and c.sources == {"adj"}
    c = m.local_path(cand(0, 1), cand(1, 2), 1e3, 30.0)  # adjacent, never seen in history
    assert c.edges == (E(0, 1), E(1, 2)) and c.sources == {"adj"} and c.score == 0.0


# ------------------------------------------------- T4 observation and transition
def test_t4_1_observation_eq8():
    full = math.log(1 / (math.sqrt(2 * math.pi) * 10.0) * math.exp(-(20.0**2) / 200.0)) + (
        math.log(2.0 * math.exp(-2.0 * 0.5))
    )
    const = math.log(1 / (math.sqrt(2 * math.pi) * 10.0)) + math.log(2.0)
    assert observation_logp(20.0, 0.5, 10.0, 2.0) == pytest.approx(full - const)
    assert observation_logp(20.0, 0.5, 10.0, 0.0) == pytest.approx(-2.0)  # heading term off


def test_t4_2_heading_angle():
    xy = np.array([[0.0, 0.0], [100.0, 0.0], [200.0, 0.0]])  # driving east
    assert heading_angle(xy, 1, 90.0) == pytest.approx(0.0)
    assert heading_angle(xy, 1, 270.0) == pytest.approx(math.pi)
    assert heading_angle(xy, 1, 0.0) == pytest.approx(math.pi / 2)
    assert heading_angle(xy, 0, 90.0) == pytest.approx(0.0)  # first point: towards the next
    assert heading_angle(np.zeros((3, 2)), 1, 123.0) == 0.0  # not moving


def test_t4_3_transition_eq11():
    lengths, mean_t = np.array([100.0, 100.0, 200.0]), np.array([10.0, 20.0, 10.0])
    v = lengths / mean_t  # Eq. 10: 10, 5, 20 m/s
    vbar = lengths.sum() / 40.0  # Eq. 9
    cos = (v * vbar).sum() / (math.sqrt((v**2).sum()) * math.sqrt(3 * vbar**2))
    assert transition_logp(lengths, mean_t, 40.0) == pytest.approx(math.log(cos))
    # the average speed cancels: the value does not depend on dt
    assert transition_logp(lengths, mean_t, 400.0) == pytest.approx(math.log(cos))
    assert transition_logp(lengths, mean_t, None) == pytest.approx(math.log(cos))
    # equal historical speeds -> 1; one segment -> 1; no usable time -> 1 (H8)
    assert transition_logp(lengths, lengths / 7.0, 40.0) == pytest.approx(0.0)
    assert transition_logp(lengths[:1], mean_t[:1], 40.0) == pytest.approx(0.0)
    assert transition_logp(lengths, np.zeros(3), 40.0) == 0.0


def test_t4_4_local_path_carries_the_transition_score():
    m = htmm([VIA5] * 2, [[10.0, 20.0, 10.0, 10.0]] * 2)
    c = m.local_path(cand(0, 1), cand(6, 7), 1e3, 60.0)
    want = transition_logp(np.full(4, 100.0), np.array([10, 20, 10, 10.0]), 60.0)
    assert c.score == pytest.approx(want)
    assert c.score < 0.0


# ------------------------------------------------------------------ T5 end to end
def matcher(routes, times=None, **kw):
    return Matcher(G, preset("HTMM", **kw), hist(routes, times))


def test_t5_1_recovers_a_noise_free_route():
    route = path(0, 1, 2, 3, 7, 11, 15)
    m = matcher([route] * 5)
    dense = np.array([G.point_on_edge(e, 50.0) for e in route])
    t = np.arange(len(dense)) * 10.0
    assert m.match(dense, t).route == route
    for keep in ([0, 2, 4, 5], [0, 3, 5]):  # sparse: gaps filled from history
        assert m.match(dense[keep], t[keep]).route == route


def test_t5_2_history_majority_decides():
    pts, t = np.array([mid(0, 1), mid(6, 7)]), np.array([0.0, 40.0])
    assert matcher([VIA5] * 10 + [VIA2]).match(pts, t).route == VIA5
    assert matcher([VIA2] * 10 + [VIA5]).match(pts, t).route == VIA2


def test_t5_3_works_without_times_and_with_empty_history():
    pts = np.array([mid(0, 1), mid(6, 7), mid(11, 15)])
    res = matcher([]).match(pts)  # no GPS times: Eq. 5 is 0 for every path (H4)
    assert res.n_segments == 1 and G.is_contiguous(res.route)
    assert [g.conn.sources for g in res.gaps] == [{"sp"}, {"sp"}]
    assert all(g.N == 0 for g in res.gaps)
    assert matcher([VIA5] * 3 + [VIA2]).match(pts[:2]).route == VIA5


def test_t5_4_gap_support_is_the_number_of_traversals():
    pts, t = np.array([mid(0, 1), mid(6, 7)]), np.array([0.0, 40.0])
    res = matcher([VIA5] * 4 + [VIA2]).match(pts, t)
    assert [g.N for g in res.gaps] == [5]
    assert [g.conn.sources for g in res.gaps] == [{"hp"}]


def test_t5_5_viterbi_equals_exhaustive_search():
    rng = np.random.default_rng(3)
    city = SyntheticCity(SynthConfig(nx=6, ny=6), seed=1)
    g = city.graph
    trips = city.trips(40)
    times = [rng.uniform(5, 30, len(t.route)).tolist() for t in trips]
    h = HistoryIndex(g, [t.route for t in trips], dmax=1e9, times=times)
    m = Matcher(g, preset("HTMM", max_cands=3), h)
    checked = 0
    for trip in city.trips(5, start_id=500):
        xy = trip.xy[::4][:4]
        t = np.arange(len(xy)) * 40.0
        res = m.match(xy, t)
        if res.n_segments != 1 or res.n_no_candidate:
            continue
        cands = res.cands
        best = -math.inf
        for choice in itertools.product(*(range(len(c)) for c in cands)):
            tot = sum(m.htmm.emissions(xy, i, cands[i])[j] for i, j in enumerate(choice))
            for i in range(len(xy) - 1):
                gc = float(np.linalg.norm(xy[i + 1] - xy[i]))
                c = m.htmm.local_path(
                    cands[i][choice[i]], cands[i + 1][choice[i + 1]], m.limit(gc), 40.0
                )
                tot = tot + c.score if c is not None else -math.inf
            best = max(best, tot)
        got = sum(
            m.htmm.emissions(xy, i, cands[i])[[c.edge for c in cands[i]].index(res.point_edge[i])]
            for i in range(len(xy))
        ) + sum(gp.conn.score for gp in res.gaps)
        assert got == pytest.approx(best)
        checked += 1
    assert checked >= 3


# ------------------------------------------------------------------ T6 integration
def test_t6_1_runs_through_the_runner(tmp_path):
    city = SyntheticCity(SynthConfig(nx=6, ny=6), seed=1)
    trips = city.trips(80)
    times = [[8.0] * len(t.route) for t in trips]
    h = HistoryIndex(city.graph, [t.route for t in trips], dmax=2000, times=times)
    dev = city.trips(6, start_id=1000)
    methods = [preset("T-SP"), preset("HTMM")]
    df_t, df_g = run_experiment(city.graph, h, dev, methods, [("d", 4)], tmp_path, {}, 1)
    ht = df_t[df_t.method == "HTMM"]
    assert len(ht) == 6 and not ht.failed.any()
    assert set(df_g[df_g.method == "HTMM"].conn_src) <= {"hp", "sp", "adj", "same", ""}
    assert df_g[df_g.method == "HTMM"].n_conn.dropna().max() <= 1
    assert ht.len_f.mean() > 0.6  # sanity only: far above a broken implementation


def test_t6_2_tuning_grid_has_the_shared_budget():
    spec = importlib.util.spec_from_file_location("tune_real", ROOT / "scripts" / "tune_real.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfgs = mod.configs("HTMM", mod.GRIDS["HTMM"], {"sigma": 10.0, "beta": 100.0})
    assert len(cfgs) == mod.BUDGET == 24
    assert len({c.name for c in cfgs}) == 24
    assert {c.decoder for c in cfgs} == {"htmm"}
    assert {(c.score.sigma, c.htmm_lam, c.htmm_w_time) for c in cfgs} == set(
        itertools.product([5, 10, 20], [1, 4], [0, 0.25, 0.5, 0.75])
    )
    assert "HTMM" in mod.ON_REQUEST


def test_t6_3_preset_and_history_requirements():
    cfg = preset("HTMM")
    assert cfg.uses_history and cfg.decoder == "htmm"
    assert (cfg.htmm_time_sim, cfg.htmm_limit_hist) == ("paper", False)  # as in the paper
    with pytest.raises(ValueError):
        Matcher(G, cfg, None)
    with pytest.raises(ValueError, match="travel time"):
        Matcher(G, cfg, HistoryIndex(G, [VIA5], dmax=1e9))  # history without times
    with pytest.raises(ValueError):
        Matcher(G, preset("HTMM", htmm_time_sim="other"), hist([VIA5]))
    # the other presets do not touch the travel times
    h = HistoryIndex(G, [VIA5], dmax=1e9)
    assert Matcher(G, preset("L1"), h).htmm is None and h.hp is None


def test_t6_4_sidecar_is_loaded_on_demand(tmp_path):
    # history parquet as build_pseudo_gt.py writes it: two trips, the second one broken
    routes = [VIA5, path(0, 1, 2) + path(8, 9, 10)]
    hp = pd.DataFrame(
        dict(
            trip_id=[7, 9],
            route=[np.array(r, dtype=np.int32) for r in routes],
            seg_starts=[np.array([0], dtype=np.int32), np.array([0, 2], dtype=np.int32)],
            start=["2014-01-01", "2014-01-02"],
        )
    )
    p = tmp_path / "hist.parquet"
    hp.to_parquet(p)
    tt = [np.arange(1, 5, dtype=np.float32), np.arange(11, 15, dtype=np.float32)]
    pd.DataFrame(dict(trip_id=[9, 7], tt=[tt[1], tt[0]])).to_parquet(times_path(str(p)))
    h = load_history(G, str(p), 3000.0)
    assert h.ttime is None  # not read until a method needs it
    hpi = hp_index_for(h)
    assert h.ttime.tolist() == [1, 2, 3, 4, 11, 12, 13, 14]
    assert len(h.ttime) == len(h.edges)
    assert hpi.paths(VIA5[0], VIA5[-1]).times(0).tolist() == [1, 2, 3, 4]
    assert history_times(times_path(str(p)), hp).tolist() == h.ttime.tolist()
