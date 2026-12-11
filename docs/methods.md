# Method and experiment names: code and paper

The code uses short preset names; the paper uses descriptive names. Results files
(`trips.parquet`) store the code names in the `method` column.

## Methods

| Code preset | Paper name | Where | Notes |
|---|---|---|---|
| `T-SP` | HMM-Shortest | `matcher.py` | Newson–Krumm HMM with one shortest connector per candidate pair; no history |
| `L1` | HMM-Select | `matcher.py`, `history.py` | hard selection of the most witnessed historical connector, else the shortest one |
| `L0` | HMM-Candidates | `matcher.py` | keeps the whole connector pool, history weight λ = 0 |
| `L2` | HMM-Fixed | `scoring.py` (`lam_mode="fixed"`) | soft score, fixed λ0 |
| `L2tau` | HMM-Fixed+τ | `scoring.py` (`lam_mode="fixed_tau"`) | as `L2` with a minimum support threshold τ |
| `L3` | HMM-Support | `scoring.py` (`lam_mode="shrink"`) | λ(N) = λ0 N / (N + α) |
| `Lalt` | HMM-SupportExp | `scoring.py` (`lam_mode="alt"`) | exponential support weight |
| `T-K` | control with three shortest paths per candidate pair | `connectors.py` | ablation control |
| `EFM-OLD` | EFM | `matcher.py`, `connectors.py` | re-implementation of EFM (Truong et al., IEEE BigData 2025): one edge per point, frequency chains |
| `GREEDY-SP` | GREEDY-SP | `matcher.py` | greedy edge choice with shortest-path gap filling |
| `FP-M` | FP-Matching | `baselines/fp_matching.py`, `baselines/fp_forest.py` | reproduced from Huang et al. (MDM 2018); project choices P1–P5 in the docstrings |
| `HTMM` | HTMM | `baselines/htmm.py`, `baselines/htmm_times.py` | re-implemented from Li, Zhang, Gao (Sensors 2022); readings H1–H10 marked in the code |
| `ST-M` | ST-M | `baselines/fmm_ext.py` | STMATCH of the FMM library (spatial score and speed bound; not the full ST-Matching) |
| `FMM` | FMM | `baselines/fmm_ext.py` | FMM library with a 2 km UBODT; covers only 30 and 60 s in Porto |

Locked configurations of every method: `configs/porto/` (`hmm.json` holds the eleven methods
tuned together; `stm.json`, `fmm.json`, `htmm.json` hold one external method each, next to
`T-SP` for reference). `configs/porto/SHA256SUMS` lists the hashes of the files used for the
test runs.

## Experiments

| Code / folder name | Paper | Script |
|---|---|---|
| `h1v2`, `confirm` | main comparison (six intervals 30–300 s, co-thinned history) | `run_real.py --test`, `h1v2_report.py` |
| `e1` | E1: fixed history reconstructed from dense GPS | `run_real.py`, `e15_report.py --what e1` |
| `e5` | E2: masks with the same number of points (uniform, random, one block, three blocks) | `e2_masks.py`, `run_real.py --masks`, `e15_report.py --what e5` |
| amendment 05, `order` | order-aware metric F_o | `run_real.py --save-routes`, `metrics.py` |
| amendments 06, 07, 07a | blind human labels (Section 5.7, `tab:human`) | `e2_blind.py`, `e1_blind.py`, `rest_blind.py` |
| cost | cost table | `h1v2_cost_sample.py`, `time_methods.py`, `h1v2_cost_report.py` |

"H1-v2" in file names is the internal name of the locked analysis that the paper reports.
