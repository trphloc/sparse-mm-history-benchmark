import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load():
    path = ROOT / "scripts" / "tune_real.py"
    spec = importlib.util.spec_from_file_location("tune_real", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_ext_rt_adds_reverse_tolerance_to_library_baselines_only():
    mod = _load()
    grids = {"FMM": mod.EXT_GRIDS["FMM"], "ST-M": mod.EXT_GRIDS["ST-M"], "L2": mod.GRIDS["L2"]}
    g = mod.ext_rt(grids)
    assert g["L2"] == mod.GRIDS["L2"]
    for n in ("FMM", "ST-M"):
        cfgs = mod.configs(n, g[n], {"sigma": 10.0, "beta": 200.0})
        assert len(cfgs) == 3 * mod.BUDGET
        assert sorted({c.ext_reverse_tol for c in cfgs}) == [0, 0.1, 0.3]
    # value 0 is the library default, so those configs equal the first tuning's configs
    zero = [c for c in mod.configs("FMM", g["FMM"], {}) if c.ext_reverse_tol == 0]
    old = mod.configs("FMM", mod.EXT_GRIDS["FMM"], {})
    assert [c.name + ",ext_reverse_tol=0" for c in old] == [c.name for c in zero]
