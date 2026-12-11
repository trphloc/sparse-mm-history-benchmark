"""E5 masks: exact point count, endpoints kept, blocks empty, runner keeps exactly the mask."""

import importlib.util
from pathlib import Path

import numpy as np

from hmm_hist import runner
from hmm_hist.data import Trip, sparsify_interval

_spec = importlib.util.spec_from_file_location(
    "e2_masks", Path(__file__).resolve().parents[1] / "scripts" / "e2_masks.py"
)
e5 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e5)


def _trip(n=400, step=10.0, tid=7):
    rng = np.random.default_rng(1)
    t = np.cumsum(np.r_[0.0, step + rng.uniform(-3, 3, n - 1)])
    return Trip(trip_id=tid, xy=np.c_[np.arange(n), np.zeros(n)].astype(float), t=t)


def test_masks_keep_n_points_and_endpoints():
    tr = _trip()
    rows = e5.masks_for(tr, 20261125)
    assert len(rows) == len(e5.PATTERNS) * len(e5.DTS) * e5.REPS
    assert len({r["mask_id"] for r in rows}) == len(rows)
    for r in rows:
        assert r["ok"]
        k = r["keep"]
        assert r["n"] == len(sparsify_interval(tr, r["dt"]))
        assert len(k) == r["n"] and k == sorted(set(k))
        assert k[0] == 0 and k[-1] == len(tr) - 1


def test_masks_are_deterministic_and_differ_by_rep():
    tr = _trip()
    a, b = e5.masks_for(tr, 1), e5.masks_for(tr, 1)
    assert [r["keep"] for r in a] == [r["keep"] for r in b]
    rnd = [r["keep"] for r in a if r["pattern"] == "random" and r["dt"] == 60.0]
    assert rnd[0] != rnd[1]


def test_block_masks_leave_a_long_gap():
    tr = _trip()
    t = tr.t
    for r in e5.masks_for(tr, 3):
        gap = np.max(np.diff(t[r["keep"]]))
        if r["pattern"] == "block1":
            assert gap >= e5.BLOCK_SHARE * (t[-1] - t[0]) - 1e-9
        if r["pattern"] == "uniform":
            assert gap < 0.5 * e5.BLOCK_SHARE * (t[-1] - t[0])


def test_runner_mask_level_keeps_exact_points():
    tr = _trip(tid=11)
    runner.MASKS[(11, 5)] = [0, 3, 9, 399]
    try:
        st = runner._sparsify(tr, ("mk", 5.0))
        assert st.meta["kept_idx"] == [0, 3, 9, 399]
        assert np.array_equal(st.t, tr.t[[0, 3, 9, 399]])
        assert runner._sparsify(tr, ("mk", 6.0)) is None
    finally:
        runner.MASKS.clear()
