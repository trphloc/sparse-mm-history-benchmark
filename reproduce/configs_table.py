"""Table tab:configs, Porto column: selected configurations read from the locked config files.

Reads configs/porto/{hmm,stm,fmm,htmm}.json, writes reproduce/out/tab_configs.csv and checks each cell
against reproduce/expected/tab_configs.csv (the Porto column as printed). Exit code 1 on mismatch.

    uv run python reproduce/configs_table.py
"""

from __future__ import annotations

import json
import sys

import pandas as pd

from common import ROOT, out


def g(x: float) -> str:
    return f"{x:g}"


def rows() -> list[tuple[str, str]]:
    c = {k: json.loads((ROOT / "configs" / "porto" / f"{k}.json").read_text()) for k in ("hmm", "stm", "fmm", "htmm")}
    h = c["hmm"]
    base = h["T-SP"]["score"]
    sel = h["L1"]["conn"]

    def soft(m: str) -> str:
        s = h[m]["score"]
        sup = "witness" if s["h_mode"] == "witness" else "mean support"
        parts = [f"lambda0={g(s['lam0'])}"]
        if s["lam_mode"] == "fixed_tau":
            parts.append(f"tau={g(s['tau'])}")
        if s["lam_mode"] in ("shrink", "alt"):
            parts.append(f"alpha={g(s['alpha'])}")
        return ", ".join(parts + [sup])

    fp, efm, gsp = h["FP-M"], h["EFM-OLD"], h["GREEDY-SP"]
    ht = c["htmm"]["HTMM"]
    st, fm = c["stm"]["ST-M"], c["fmm"]["FMM"]
    return [
        ("HMM base (sigma, beta)", f"({g(base['sigma'])}, {g(base['beta'])}) m"),
        ("HMM-Select", f"{sel['history_routes']} witnessed sequences, "
         f"{'one frequency chain' if sel['efm_chain'] else 'no chain'} of depth {sel['efm_max_depth']}"),
        ("HMM-Fixed", soft("L2")),
        ("HMM-Fixed+tau", soft("L2tau")),
        ("HMM-Support", soft("L3")),
        ("HMM-SupportExp", soft("Lalt")),
        ("FP-Matching", f"sigma={g(fp['score']['sigma'])} m, beta_FP={g(fp['fp_beta'])}, k={fp['max_cands']}"),
        ("EFM", f"N_min={efm['min_support']}, heading {g(efm['heading_tol'])} deg"),
        ("GREEDY-SP", f"r_c={g(gsp['radius'])} m, heading {g(gsp['heading_tol'])} deg"),
        ("HTMM", f"sigma={g(ht['score']['sigma'])} m, heading rate {g(ht['htmm_lam'])}, w_time={g(ht['htmm_w_time'])}"),
        ("ST-M", f"k={st['max_cands']}, r_c={g(st['radius'])} m, sigma_GPS={g(st['ext_gps_error'])} m, "
         f"v_max={g(st['ext_vmax'])} m/s, reverse tol {g(st['ext_reverse_tol'])}"),
        ("FMM", f"k={fm['max_cands']}, r_c={g(fm['radius'])} m, sigma_GPS={g(fm['ext_gps_error'])} m, "
         f"reverse tol {g(fm['ext_reverse_tol'])}"),
    ]


def main() -> None:
    got = pd.DataFrame(rows(), columns=["method", "porto"])
    got.to_csv(out("tab_configs.csv"), index=False)
    exp = pd.read_csv(ROOT / "reproduce" / "expected" / "tab_configs.csv")
    bad = 0
    for e, (_, gv) in zip(exp.itertuples(), got.iterrows()):
        ok = e.method == gv.method and e.porto == gv.porto
        bad += not ok
        print(f"{'ok  ' if ok else 'DIFF'} {gv.method}: {gv.porto}" + ("" if ok else f"   (paper: {e.porto})"))
    if len(exp) != len(got):
        bad += 1
    print(f"tab:configs: {len(got) - bad}/{len(got)} cells match")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
