import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


man_mod = _load("h1v2_manifest")
rep_mod = _load("h1v2_report")
pgt_mod = _load("build_pseudo_gt")


def _trips(n=6, pts=40, step=15.0):
    rows = []
    for k in range(n):
        t = np.arange(pts) * step
        rows.append(
            dict(
                trip_id=100 + k,
                taxi_id=7 + k % 2,
                start=f"2014-06-0{1 + k % 3} 08:00:00",
                end=f"2014-06-0{1 + k % 3} 08:30:00",
                n=pts,
                x=list(np.arange(pts) * 100.0),
                y=[0.0] * pts,
                t=list(t),
            )
        )
    rows.append(dict(rows[0], trip_id=999, start="2014-07-02 08:00:00"))  # outside the month
    rows.append(dict(rows[0], trip_id=998, n=4, x=[0.0] * 4, y=[0.0] * 4, t=[0.0, 1, 2, 3]))
    return pd.DataFrame(rows)


def test_select_rule_and_exclusion():
    df = _trips()
    sel = man_mod.select(df, "2014-06-01", "2014-07-01", 5, {101})
    assert set(sel.trip_id) == {100, 102, 103, 104, 105}


def test_rank_is_permutation_and_independent_of_row_order():
    ids = pd.Series([5, 3, 9, 1, 7])
    r1 = man_mod.rank(ids, 0)
    r2 = man_mod.rank(ids.iloc[::-1].reset_index(drop=True), 0)
    assert sorted(r1) == list(range(5))
    assert dict(zip(ids, r1, strict=True)) == dict(zip(ids.iloc[::-1], r2, strict=True))


def test_trip_features_kept_and_flags():
    t = [0, 15, 30, 45, 400, 415]  # one 355 s gap
    x = [0, 100, 200, 300, 400, 20000]  # last step 19.6 km in 15 s
    f = man_mod.trip_features(x, [0] * 6, t)
    assert f["kept_dt30"] == 4  # 0, 30, 400, 415 (end kept)
    assert f["kept_dt300"] == 3  # 0, 400, 415
    assert f["flag_gap300"] and f["flag_jump200"]
    assert f["max_gap_s"] == pytest.approx(355)


def test_build_and_eligible_renumber_ranks():
    df = _trips()
    sel = man_mod.select(df, "2014-06-01", "2014-07-01", 5, set())
    man = man_mod.build(sel, 1)
    assert list(man["rank"]) == list(range(len(man)))
    assert (man.kept_dt300 == 3).all()  # 585 s trips at 15 s: 0, 300, 585
    assert man_mod.eligible(man, 5).empty
    el = man_mod.eligible(man, 3)
    assert list(el["rank"]) == list(range(len(el)))
    assert (el.rank_all == man["rank"]).all()


def test_read_ids_from_manifest_top(tmp_path):
    p = tmp_path / "m.csv"
    pd.DataFrame({"trip_id": [10, 11, 12], "rank": [2, 0, 1]}).to_csv(p, index=False)
    assert set(pgt_mod.read_ids(str(p), 2)) == {11, 12}
    assert set(pgt_mod.read_ids(str(p))) == {10, 11, 12}


def test_boot_cluster_matches_mean_and_is_wider_with_correlated_clusters():
    d = np.array([0.02, 0.02, 0.02, -0.01, -0.01, -0.01, 0.03, 0.03, 0.03])
    cl = np.repeat(["a", "b", "c"], 3)
    est, lo, hi = rep_mod.boot_cluster(d, cl, n=2000)
    est2, lo2, hi2 = rep_mod.boot_mean(d, n=2000)
    assert est == pytest.approx(d.mean()) == pytest.approx(est2)
    assert hi - lo > hi2 - lo2


def _run_rows(trips, f_of):
    rows = []
    for t in trips:
        for v in rep_mod.LEVELS:
            for m in ["T-SP", "L1", "L2", "L3", "FP-M", "EFM-OLD"]:
                rows.append(
                    dict(
                        method=m,
                        level=rep_mod.level_name(v),
                        trip_id=t,
                        len_f=f_of(m, v, t),
                        n_segments=1,
                    )
                )
    return pd.DataFrame(rows)


def test_analyse_coverage_and_primary():
    trips = [1, 2, 3, 4]
    run = _run_rows(trips[:3], lambda m, v, t: 0.9 + (0.02 if m == "L1" else 0.0))
    man = pd.DataFrame(
        dict(
            trip_id=trips,
            rank=range(4),
            vehicle_day=["a", "a", "b", "c"],
            flag_gap300=[False, True, False, False],
            flag_jump200=False,
            **{f"kept_dt{v}": [5, 6, 9, 5] for v in rep_mod.LEVELS},
        )
    )
    pgt = pd.DataFrame(dict(trip_id=[1, 2, 3, 4], n_segments=[1, 1, 1, 2]))
    res = rep_mod.analyse(run, man, pgt)
    assert res["coverage"] == dict(selected=4, resolvable=3, unknown_broken=1, unknown_missing=0)
    c = res["contrasts"].set_index(["set", "contrast"])
    assert c.loc[("6 levels (primary)", "L1 − T-SP"), "est"] == pytest.approx(0.02)
    assert c.loc[("without GPS-flagged trips", "L1 − T-SP"), "n"] == 2
    assert "| 6 levels (primary) | L1 − T-SP | 3 |" in rep_mod.markdown(res, "x")


def test_analyse_all_trips_version_adds_point_cohorts():
    trips = [1, 2, 3]
    run = _run_rows(trips, lambda m, v, t: 0.9 + (0.01 * t if m == "L1" else 0.0))
    kept = {f"kept_dt{v}": [2, 5, 9] for v in rep_mod.LEVELS}
    man = pd.DataFrame(
        dict(
            trip_id=trips,
            rank=range(3),
            vehicle_day=["a", "b", "c"],
            flag_gap300=False,
            flag_jump200=False,
            **kept,
        )
    )
    pgt = pd.DataFrame(dict(trip_id=trips, n_segments=1))
    c = rep_mod.analyse(run, man, pgt)["contrasts"].set_index(["set", "contrast"])
    assert c.loc[(">= 5 points at all 6 levels", "L1 − T-SP"), "est"] == pytest.approx(0.025)
    assert c.loc[("300 s keeps 2 points", "L1 − T-SP"), "n"] == 1
