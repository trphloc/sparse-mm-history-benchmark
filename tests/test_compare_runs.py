import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _load():
    path = ROOT / "scripts" / "compare_runs.py"
    spec = importlib.util.spec_from_file_location("compare_runs", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_compare_ignores_time_and_order_but_not_values():
    mod = _load()
    keys = ["method", "level", "trip_id"]
    a = pd.DataFrame(
        dict(method=["L1", "T-SP"], level=["dt=30.0"] * 2, trip_id=[1, 1], len_f=[0.9, 0.8],
             seconds=[1.0, 2.0])
    )  # fmt: skip
    b = a.iloc[::-1].assign(seconds=[9.0, 9.0])
    assert mod.compare(a, b, keys) == (0, [])
    c = a.assign(len_f=[0.9, 0.8000001])
    assert mod.compare(a, c, keys)[0] == 1


def test_only_level_filters_rows():
    mod = _load()
    a = pd.DataFrame(dict(method=["L1"] * 2, level=["dt=120.0", "dt=180.0"], trip_id=[1, 1]))
    assert list(mod.only_level(a, "dt=120.0").level) == ["dt=120.0"]
    assert len(mod.only_level(a, "")) == 2
