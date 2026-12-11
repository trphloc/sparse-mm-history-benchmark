# Sparse GPS map matching with reconstructed history: Porto artifact

Code, locked configurations, fixed trip lists and blind human route labels for the Porto part of
the paper

> **How Sampling Interval and History Reconstruction Change the Ranking of Sparse GPS Map
> Matching Methods** (under review).

The paper compares hidden Markov model (HMM) map matching with and without historical
trajectories, FP-Matching, EFM, HTMM, ST-Matching and FMM on sparse taxi GPS, in two cities.
This repository covers **Porto only**. The data of the other city (Domain A in the paper) cannot
be released, so its numbers cannot be reproduced from this repository.

## Contents

| Path | What |
|---|---|
| `src/hmm_hist/` | matcher package: road graph, candidates, connectors, history index, scoring, Viterbi decoding, metrics, runner; `baselines/` holds FP-Matching, HTMM and the FMM library wrapper |
| `scripts/` | data preparation, reference and history reconstruction, runs, reports, scoring against the blind labels |
| `configs/porto/` | the configurations selected on development set A and used for every test run, with `SHA256SUMS` |
| `data/porto/*.csv` | fixed Porto trip lists (public `TRIP_ID`s of the UCI data, no coordinates), see below |
| `data/porto/blind-labels/` | 300 Porto routes traced by one author from the raw GPS points, without seeing any method output |
| `checksums/` | sha256 of the public inputs and of the files built from them, with counts |
| `docker/fmm/Dockerfile` | builds the FMM library (for the ST-M and FMM baselines); see `NOTICE` |
| `reproduce/` | `Makefile` with one target per pipeline step, from download to tables (see below), and the scripts that rebuild every Porto table and the Porto numbers in the text, each checked against the paper (`reproduce/expected/`) |
| `docs/protocol/` | the analysis protocol and its amendments (English translation, Porto part) |
| `docs/methods.md` | code preset names (`T-SP`, `L1`, …) and the method names of the paper |
| `tests/` | unit tests on synthetic data; no download needed |

Method names differ between code and paper: `T-SP` is HMM-Shortest, `L1` is HMM-Select,
`EFM-OLD` is EFM, and experiment E2 of the paper is called E5 in the code and in run folders.
The full table is in `docs/methods.md`.

## Install

Python 3.12 and [uv](https://docs.astral.sh/uv/) 0.12 or newer:

```bash
uv sync --frozen
uv run pytest -q          # 160 tests on synthetic data, about 10 s
```

ST-M and FMM need the FMM library, built in Docker:

```bash
docker build -t hmm-hist-fmm -f docker/fmm/Dockerfile .
```

## Reproducing the results

All commands run from the repository root. `make -f reproduce/Makefile help` lists the targets.

### Level A: tables from the per-trip outputs (minutes, a laptop)

Download the results bundle `porto-results-v1.tar.gz` (about 214 MB, 252 MB extracted) from the
release [v1.0-sstd2027-submission](https://github.com/trphloc/sparse-mm-history-benchmark/releases/tag/v1.0-sstd2027-submission)
(sha256 `877b938c94564e4d1b0bc4bcf76c29d2d3bd479a06cf129adce88e75a463b22c`) and extract it at the repository root. It adds `runs/h1v2-porto/` (one row per method,
interval and trip, with recall, precision and F, plus the saved routes of the labeled trips) and
`data/h1v2/` (the E2 masks). `BUNDLE-SHA256SUMS` lists every file.

```bash
tar -xzf porto-results-v1.tar.gz
make -f reproduce/Makefile tables       # about 10 min, 3 GB RAM
```

Each table script in `reproduce/` (listed below) writes its table to `reproduce/out/`, compares
the Porto numbers listed in `reproduce/expected/*.csv` (copied from the paper, one row per number)
with the computed values and stops with an error on any difference.

| Script | Paper |
|---|---|
| `configs_table.py` | Table "Selected configurations" (Porto column) |
| `main_tables.py` | overall comparison, HMM variants and controls, F by sampling interval; contrasts in Sects. 5.1–5.2 |
| `connect.py` | retained observations and disconnected predictions; scoring disconnected routes as zero |
| `e1_e2.py` | E1 (dense history) and E2 (equal density masks) |
| `order.py` | order-aware score F_o (threats to validity) |
| `coverage.py` | trips by reference status, Δ_U* |
| `mechanisms.py` | mechanisms and errors (the numbers that need only per-trip outputs) |
| `human.py` | comparison with the manual route labels (Porto half) |

The manual-label table uses the per-trip label scores stored in the bundle. To score the saved
routes against `data/porto/blind-labels/` again, build the road graph (Level C, first two steps)
and run `make -f reproduce/Makefile score-blind` (about 3 min); it checks that every score equals the
stored one.

Not reproduced from the bundle, because they need the road graph, the dense-GPS references or the
history: the "Path km" and "No cand." columns of the coverage table, the route-feature tertiles
and the support saturation of Sect. 5.5. They follow from a Level C rerun. The cost table is not
reproduced: timings depend on the hardware. `scripts/time_methods.py`,
`scripts/h1v2_cost_sample.py` and `scripts/h1v2_cost_report.py` are the measurement scripts.

### Level C: rerun the experiments (about 37 h wall time at 48 workers)

Needs `make`, `curl`, `unzip`, Docker and about 20 GB of free disk (the FMM table alone is
7.3 GB).

```bash
make -f reproduce/Makefile data graph check-inputs   # download, cut Porto, convert trips, build graph
make -f reproduce/Makefile manifest pgt history       # cohorts, dense-GPS references, history
make -f reproduce/Makefile docker fmm-network         # FMM library and its 2 km table (ST-M, FMM)
make -f reproduce/Makefile all-runs RUNS=runs/rerun W=48
make -f reproduce/Makefile score-blind RUNS=runs/rerun   # label scores into runs/rerun/*/score/
make -f reproduce/Makefile tables RUNS=runs/rerun
```

`check-inputs` stops if a downloaded file differs from `checksums/inputs.sha256`. With the
bundle extracted, the E2 mask files in `data/h1v2/` are taken from it rather than rebuilt; move
that folder aside before the rerun to rebuild them too.

`checksums/inputs.sha256` and `checksums/counts.json` describe the inputs (181,486 nodes and
347,442 directed edges for the road graph). The hashes of `.pkl` and `.parquet` files can change
with library versions; the counts should not (`check-inputs` compares both). `make manifest` checks the cohort manifests against
`checksums/derived.sha256`. A clean rerun from this repository on a sample (500 test trips, every method of the main
condition, six intervals; inputs, cohorts, dense-GPS references and one history level rebuilt)
reproduced the stored per-trip outputs exactly, except for run times. Compare a rerun with the bundle by
`uv run python scripts/compare_runs.py runs/h1v2-porto/confirm/tn12 runs/rerun/confirm/tn12`.

The peak memory is about 90 GB (dense history, 48 workers); use fewer workers (`W=`) on smaller
machines. Results do not depend on the number of workers. Reading the test month requires
`HMM_HIST_CONFIRM=1`, which the Makefile sets for the test runs only.

Months: history January–April 2014, development May 2014, test June 2014 (Europe/Lisbon time).
Random seeds are fixed in the scripts (`--seed` defaults) and recorded in every output manifest.

## Fixed trip lists (`data/porto/`)

| File | Content |
|---|---|
| `cohort-all.csv`, `cohort-ge5.csv` | first 15,000 trips of the ranked test-month manifests (all trips; trips keeping at least 5 points at every interval), with the input-only fields used by the analysis |
| `test-union-15k.csv` | union of the two cohorts (trips with a reference route) |
| `excluded-seen.csv` | 592 test-month trips removed before ranking because earlier results on them had been seen |
| `dev-A.csv`, `dev-B.csv` | development trips for tuning (A) and checks (B) |
| `e1-sub2000.csv` | E1 sample for HMM-Select with the dense history |
| `e2-sample.csv`, `e2-sub500.csv` | E2 trips (2,000) and the HMM-Select subsample (500) |
| `order-sub1000.csv` | 1,000 trips of the order-aware metric F_o |
| `cost-sample.csv` | seeded random order of the trips used for the cost table |
| `blind-pool.csv`, `blind300.csv` | pool from which labeling tasks were drawn, and the 300 labeled trips in presentation order |

## Blind labels (`data/porto/blind-labels/`)

One JSON file per trip in `author1/`. `route` is the list of edge ids of the road graph built above
(`graph_sha256` must match); `-1` marks a stretch on a road that is missing from the 2014 graph
(`U` in the paper). 41 of the 300 trips contain such a stretch. One trip (#19 in presentation
order) keeps one edge driven against its direction, as labeled. The labels were traced by one
author; there is no second labeler. `sample.json` describes how the tasks were drawn: with
`ids_from`, the tasks come from `blind-pool.csv` (`pick: random` for all 300). The arguments `random`, `hard`, `pool`, `min_km`, `max_km` and `max_points` belong to the
tool's other sampling mode and were not applied (labeled trips range from 0.04 to 30 km).

## Limitations

- The reference routes of the main comparison are HMM matches of the dense GPS, not ground truth.
- FP-Matching is reproduced and HTMM re-implemented from the papers, without original code.
- ST-M is the STMATCH of the FMM library, which lacks the temporal score of the original
  ST-Matching.
- Cost was measured on one host; timings depend on the hardware.

## Citation

Please cite the paper above; `CITATION.cff` gives the authors and the reference.

## Licence and data credits

Code: Apache License 2.0 (`LICENSE`; `NOTICE` lists the FMM library and the changes made when
building it). Data in `data/porto/`, `configs/porto/` and the results bundle: Open Database
License 1.0 (`LICENSE-DATA.md`).

Porto taxi trajectories: UCI Machine Learning Repository, "Taxi Service Trajectory - Prediction
Challenge, ECML PKDD 2015", DOI 10.24432/C55W25, CC BY 4.0. Road network: © OpenStreetMap
contributors, ODbL 1.0, extract by Geofabrik GmbH. The edge ids in `data/porto/blind-labels/`
refer to a graph derived from OpenStreetMap.
