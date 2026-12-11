"""Remaining H1-v2 methods with blind labels (amendment 07a): method sets and contrast pairs."""

import importlib.util
from pathlib import Path

_root = Path(__file__).resolve().parents[1] / "scripts"
_spec = importlib.util.spec_from_file_location("rest_blind", _root / "rest_blind.py")
rb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rb)


def test_method_sets():
    assert len(rb.SIX) == 13 and len(set(rb.SIX)) == 13
    assert set(rb.NEW) | set(rb.REUSED) == set(rb.SIX)
    assert not set(rb.NEW) & set(rb.REUSED)
    assert all(m in rb.e2.NAME for m in rb.SIX + ["FMM"])
    assert rb.e2.NAME["L3"] == "HMM-Support" and rb.e2.NAME["EFM-OLD"] == "EFM"


def test_pairs_vs_tsp_and_l1():
    p = rb.pairs_for(["T-SP", "L1", "L2", "FMM"])
    assert p == [("L2", "T-SP"), ("L1", "L2"), ("FMM", "T-SP"), ("L1", "FMM")]
    assert len(rb.pairs_for(rb.SIX)) == 2 * 11


def test_tables_run_with_all_names():
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(0)
    rows = [
        dict(method=m, cell=c, trip_id=t, f_ref=f, f_hum=f, ord_f_ref=f, ord_f_hum=f)
        for t in range(20)
        for c in ["dt=30.0", "dt=60.0"]
        for m in rb.SIX + ["FMM"]
        for f in [rng.uniform(0.5, 1.0)]
    ]
    sc = pd.DataFrame(rows)
    means, con, ranks = rb.e2.contrast_tables(
        sc, ["dt=30.0", "dt=60.0"], rb.pairs_for(rb.SIX + ["FMM"]), rb.SIX + ["FMM"]
    )
    assert len(ranks) == 2 and all(r["same"] for r in ranks)
    assert all(abs(c["bab"]) < 1e-12 for c in con)
