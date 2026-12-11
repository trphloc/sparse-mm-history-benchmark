"""FMM / ST-M wrapper (baselines/fmm_ext.py): piece cutting and MatchResult assembly.

The FMM library itself only exists in the Docker image; here a fake backend stands in for it.
"""

import numpy as np

from hmm_hist.baselines.fmm_ext import match_pieces, windows
from hmm_hist.graph import RoadGraph
from hmm_hist.matcher import Matcher, preset


def test_windows_cut_at_unconnectable_pairs():
    breaks = {3}  # points 3 and 4 cannot be connected
    ok = lambda s, e: not any(s <= b < e - 1 for b in breaks)  # noqa: E731
    assert windows(10, ok) == [(0, 4), (4, 10)]
    assert windows(5, lambda s, e: True) == [(0, 5)]


def test_windows_skip_unmatchable_point():
    bad = {2}  # point 2 has no candidate: any window containing it fails
    ok = lambda s, e: not any(s <= b < e for b in bad)  # noqa: E731
    assert windows(6, ok) == [(0, 2), (3, 6)]


def test_windows_lone_point_needs_a_neighbour():
    # the library cannot match a single point but can match pairs
    ok = lambda s, e: e - s >= 2  # noqa: E731
    assert windows(4, ok) == [(0, 4)]
    assert windows(1, ok) == []


def _line_graph(n: int) -> RoadGraph:
    xy = np.array([[100.0 * i, 0.0] for i in range(n + 1)])
    u = np.arange(n)
    return RoadGraph(
        node_xy=xy, edge_u=u, edge_v=u + 1, edge_ext=[(str(i), str(i + 1)) for i in range(n)],
        node_ext=[str(i) for i in range(n + 1)],
    )  # fmt: skip


def test_match_ext_assembles_route_pieces_and_gaps():
    g = _line_graph(6)
    xy = np.array([[50.0, 1.0], [150.0, 1.0], [350.0, 1.0], [450.0, 1.0], [550.0, 1.0]])
    calls = []

    def fake(pts, t):  # points 1 and 2 cannot be connected; otherwise the edge under each point
        calls.append(len(pts))
        xs = pts[:, 0]
        if any(a < 200 < b for a, b in zip(xs[:-1], xs[1:], strict=False)):
            return None
        first, last = int(xs[0] // 100), int(xs[-1] // 100)
        cpath = list(range(first, last + 1))
        return cpath, [int(x // 100) - first for x in xs]

    m = Matcher(g, preset("FMM"))
    m._ext_backend = fake
    res = m.match(xy, np.arange(5) * 30.0)
    assert res.route == [0, 1, 3, 4, 5]
    assert res.seg_starts == [0, 2] and res.n_segments == 2
    assert res.point_edge == [0, 1, 3, 4, 5]
    assert res.point_pos == [0, 1, 2, 3, 4]
    assert [(gp.t0, gp.t1, gp.conn.edges) for gp in res.gaps] == [
        (0, 1, (0, 1)), (2, 3, (3, 4)), (3, 4, (4, 5))
    ]  # fmt: skip
    assert res.n_no_candidate == 0
    assert m.coverage(xy, res, res.route, res.point_pos) == []


def test_match_pieces_passes_times_of_each_window():
    seen = []

    def fake(pts, t):
        seen.append(None if t is None else list(t))
        return [0], [0] * len(pts)

    match_pieces(np.zeros((3, 2)), np.array([0.0, 30.0, 60.0]), fake)
    assert seen[0] == [0.0, 30.0, 60.0] or [0.0, 30.0, 60.0] in seen


def test_presets_use_library_decoders():
    assert preset("FMM").decoder == "fmm" and not preset("FMM").uses_history
    st = preset("ST-M", ext_vmax=20.0, ext_gps_error=10.0)
    assert st.decoder == "stmatch" and st.ext_vmax == 20.0 and st.ext_gps_error == 10.0
