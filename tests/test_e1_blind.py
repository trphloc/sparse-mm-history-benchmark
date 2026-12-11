"""E1 with blind labels (amendment 07): contrast definitions, gates, tables."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_root = Path(__file__).resolve().parents[1] / "scripts"
_spec = importlib.util.spec_from_file_location("e1_blind", _root / "e1_blind.py")
e1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e1)


def test_contrast_definitions_match_amendment():
    c = e1.CONTRASTS
    assert {k for k, v in c.items() if v[0] == "a"} == {f"G {m}" for m in e1.HIST}
    assert c["G FP-M"][1] == {"FP-M:D": 1, "FP-M": -1}
    assert len([k for k, v in c.items() if v[0] == "b"]) == 7
    assert c["L1:D - EFM-OLD:D"][1] == {"L1:D": 1, "EFM-OLD:D": -1}
    assert c["G FP-M - G L1"][1] == {"FP-M:D": 1, "FP-M": -1, "L1:D": -1, "L1": 1}
    assert {k for k, v in c.items() if v[0] == "d"} == {
        "G FP-M - G L1",
        "G FP-M - G HTMM",
        "G FP-M - G EFM-OLD",
    }
    assert set(e1.DENSE6) <= set(e1.ALL) and set(e1.SPARSE6) <= set(e1.ALL)
    assert e1.NAME["L1:D"] == "HMM-Select·D" and e1.e2.NAME["FP-M:D"] == "FP-M·D"


def test_minus_drops_zero_terms():
    assert e1.minus({"a": 1, "b": -1}, {"a": 1, "c": -1}) == {"b": -1, "c": 1}


def test_lincon():
    w = pd.DataFrame({"x": [1.0, 2.0], "y": [0.5, 0.5]})
    assert list(e1.lincon(w, {"x": 1, "y": -1})) == [0.5, 1.5]


def _scores(n=30, seed=1):
    """FP-M:D is 0.05 better than FP-M by the reference only (shared construction); the rest
    of the methods are the same by both sources."""
    rng = np.random.default_rng(seed)
    rows = []
    for t in range(n):
        for lv in e1.LEVELS:
            for m in e1.ALL:
                f = rng.uniform(0.6, 0.9)
                bonus = 0.05 if m == "FP-M:D" else 0.0
                rows.append(
                    dict(
                        method=m,
                        level=lv,
                        cell=lv,
                        trip_id=t,
                        f_ref=f + bonus,
                        f_hum=f,
                        ord_f_ref=f + bonus,
                        ord_f_hum=f,
                    )
                )
    return pd.DataFrame(rows)


def test_contrast_rows_bab_and_gain_order():
    con = pd.DataFrame(e1.contrast_rows(_scores()))
    r = con[(con.cell == "mean") & (con.contrast == "G FP-M")].iloc[0]
    assert r.bab == pytest.approx(0.05) and r.ref - r.hum == pytest.approx(0.05)
    r = con[(con.cell == "dt=30.0") & (con.contrast == "G L1")].iloc[0]
    assert r.bab == pytest.approx(0.0)
    r = con[(con.cell == "mean") & (con.contrast == "L1:D - FP-M:D")].iloc[0]
    assert r.bab == pytest.approx(-0.05)
    r = con[(con.cell == "mean") & (con.contrast == "G FP-M - G HTMM")].iloc[0]
    assert r.bab == pytest.approx(0.05)
    assert len(con) == 7 * len(e1.CONTRASTS)
    go = pd.DataFrame(e1.gain_order(con))
    assert len(go) == 7 and go.order_ref.str.count(">").eq(3).all()
    means = pd.DataFrame(e1.mean_rows(_scores()))
    assert len(means) == 7 * len(e1.ALL)


def _refs(f):
    return pd.DataFrame(dict(trip_id=[1, 2], p=[1.0, 0.9], r=[1.0, 0.8], f=f))


def _sc(f_hum):
    return pd.DataFrame(
        dict(method=["T-SP", "L1", "FP-M:D"], level=["dt=30.0"] * 3, trip_id=[1, 1, 1], f_hum=f_hum)
    )


def test_label_check():
    sc06 = _sc([0.5, 0.6, 0.0]).iloc[:2]
    ok = e1.label_check(_refs([1.0, 0.85]), _sc([0.5, 0.6, 0.9]), _refs([1.0, 0.85]), sc06)
    assert ok["passed"] and ok["hum_rows"] == 2  # dense rows are not compared
    bad = e1.label_check(_refs([1.0, 0.84]), _sc([0.5, 0.6, 0.9]), _refs([1.0, 0.85]), sc06)
    assert not bad["passed"]
    bad = e1.label_check(_refs([1.0, 0.85]), _sc([0.5, 0.61, 0.9]), _refs([1.0, 0.85]), sc06)
    assert not bad["passed"]
    bad = e1.label_check(
        _refs([1.0, 0.85]).iloc[:1], _sc([0.5, 0.6, 0.9]), _refs([1.0, 0.85]), sc06
    )
    assert not bad["passed"] and bad["ref_unmatched"] == 1
