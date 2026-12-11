"""E2 blind labels (amendment 06): order, stopping rule, mask ids, reproduction gate, scoring."""

import importlib.util
import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_root = Path(__file__).resolve().parents[1] / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _root / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


e2 = _load("e2_blind")
e5 = _load("e2_masks")


class G:
    def __init__(self, lengths):
        self.edge_len = np.asarray(lengths, float)


def test_presentation_order_matches_label_server():
    ids = list(range(100, 160))
    ref = list(ids)
    random.Random("order-loc").shuffle(ref)  # labeling tool order
    assert e2.presentation_order(ids, "loc") == ref
    assert e2.presentation_order(ids, "other") != ref


def test_consecutive_prefix_stops_at_first_gap():
    order = [5, 3, 9, 1, 7]
    prefix, beyond = e2.consecutive_prefix(order, {5: "done", 3: "cannot", 1: "done"})
    assert prefix == [5, 3] and beyond == [1]
    assert e2.consecutive_prefix(order, {})[0] == []


def test_known_edges_drops_unknown_keeps_others():
    assert e2.known_edges([1, -1, 2, 3, -1]) == [1, 2, 3]


def test_mask_meta_inverts_e5_mask_id():
    for p, pat in enumerate(e5.PATTERNS):
        for d, dt in enumerate(e5.DTS):
            for r in range(e5.REPS):
                assert e2.mask_meta(e5.mask_id(p, d, r)) == (pat, dt, r)
    assert e2.PATTERNS == e5.PATTERNS and e2.DTS == e5.DTS and e2.REPS == e5.REPS


def test_same_masks_detects_difference():
    a = pd.DataFrame(
        dict(trip_id=[1, 1], mask_id=[0, 1], ok=[True, True], n=[3, 3], keep=[[0, 2, 5], [0, 3, 5]])
    )
    b = a.copy()
    assert e2.same_masks(a, b) == (2, 0)
    b.loc[1, "keep"] = [0, 4, 5]
    assert e2.same_masks(a, b) == (2, 1)


def _runs(f_shift=0.0):
    return pd.DataFrame(
        dict(
            method=["A", "A", "B"],
            level=["dt=30.0"] * 3,
            trip_id=[1, 2, 1],
            len_f=[0.5, 0.7, 0.9 + f_shift],
        )
    )


def test_repro_check_passes_and_fails():
    assert e2.repro_check(_runs(), _runs())["passed"]
    r = e2.repro_check(_runs(1e-6), _runs())
    assert not r["passed"] and r["n_diff_gt_tol"] == 1
    r = e2.repro_check(_runs(), _runs().iloc[:2])
    assert not r["passed"] and r["missing_old"] == 1
    # rows outside the allowed trips of a method are not checked
    assert e2.repro_check(_runs(), _runs().iloc[[0, 2]], only={"A": {1}})["passed"]


def test_score_rows_against_label_and_reference():
    g = G([10.0, 20.0, 30.0, 40.0])
    runs = pd.DataFrame(
        dict(
            method=["A", "B"],
            level=["dt=30.0", "dt=30.0"],
            trip_id=[7, 7],
            len_f=[0.1, 0.2],
            ord_f=[0.1, 0.2],
            route_pred=[[0, 1, 2], [0, 3]],
            route_ref=[[0, 1, 2], [0, 1, 2]],
        )
    )
    sc, refs = e2.score_rows(g, runs, {7: [0, 1, 2]})
    a = sc.set_index("method")
    assert a.loc["A", "f_hum"] == pytest.approx(1.0)
    # B: overlap 10 of pred 50, label 60
    p, r = 10 / 50, 10 / 60
    assert a.loc["B", "f_hum"] == pytest.approx(2 * p * r / (p + r))
    assert a.loc["B", "f_ref"] == 0.2  # copied from the run (scored against the reference)
    assert refs.f.iloc[0] == pytest.approx(1.0)
    runs.loc[1, "route_ref"] = [0, 1]
    with pytest.raises(ValueError):
        e2.score_rows(g, runs, {7: [0, 1, 2]})


def test_boot_is_deterministic_and_brackets_mean():
    d = np.random.default_rng(3).normal(0.02, 0.1, 300)
    m, lo, hi = e2.boot(d)
    assert e2.boot(d) == (m, lo, hi) and lo < m < hi and m == pytest.approx(d.mean())


def _toy_scores(n=40, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for t in range(n):
        for c in ["c1", "c2"]:
            for m in e2.METHODS:
                fr = rng.uniform(0.6, 1.0)
                fh = fr - (0.05 if m == "L1" else 0.0)  # human label lowers only L1
                rows.append(
                    dict(
                        method=m, cell=c, trip_id=t, f_ref=fr, f_hum=fh, ord_f_ref=fr, ord_f_hum=fh
                    )
                )
    return pd.DataFrame(rows)


def test_contrast_tables_bab_equals_ref_minus_human():
    sc = _toy_scores()
    means, con, ranks = e2.contrast_tables(sc, ["c1", "c2"], e2.PAIRS, e2.METHODS)
    con = pd.DataFrame(con)
    r = con[(con.cell == "mean") & (con.contrast == "L1 - T-SP")].iloc[0]
    assert r.bab == pytest.approx(0.05) and r.ref - r.hum == pytest.approx(0.05)
    r = con[(con.cell == "c1") & (con.contrast == "FP-M - T-SP")].iloc[0]
    assert r.bab == pytest.approx(0.0)
    assert len(ranks) == 2 and {x["cell"] for x in ranks} == {"c1", "c2"}
    assert e2.complete_trips(sc, ["c1", "c2"], e2.METHODS) == list(range(40))
    assert e2.complete_trips(sc.iloc[1:], ["c1", "c2"], e2.METHODS) == list(range(1, 40))


def test_pattern_diffs_block_minus_uniform():
    rows = []
    for t in range(30):
        for dt in e2.DTS:
            for pat, base in (("uniform", 0.9), ("block1", 0.8)):
                for m in e2.METHODS:
                    f = base - (0.1 if (pat == "block1" and m == "L1") else 0.0)
                    rows.append(
                        dict(method=m, cell=f"{pat}@{int(dt)}", trip_id=t, f_ref=f, f_hum=f - 0.01)
                    )
    out = pd.DataFrame(e2.pattern_diffs(pd.DataFrame(rows), list(range(30)), "uniform,block1"))
    r = out[(out.cell == "block1-uniform@60") & (out.contrast == "L1")].iloc[0]
    assert (
        r.ref == pytest.approx(-0.2)
        and r.hum == pytest.approx(-0.2)
        and r.bab == pytest.approx(0.0)
    )
    r = out[(out.cell == "block1-uniform@120") & (out.contrast == "L1 - FP-M")].iloc[0]
    assert r.ref == pytest.approx(-0.1)
