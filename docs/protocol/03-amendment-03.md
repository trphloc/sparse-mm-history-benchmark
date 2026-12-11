# Amendment 03 — adding HTMM (re-implementation) to H1-v2

*English translation of the original document. Parts on the non-public Domain A,
dates and internal references were removed; marked [Domain A part removed] where a passage was
cut. Content is otherwise unchanged.*

- **Decision:** internal decision (the authors approved the order "cost measurement on 500 →
  HTMM → measure 2,000 cold → warm" and asked to "commit everything and push").
- **Original locked version:** the protocol (sha256 `5347659c…`), kept unchanged. The run still
  passes the original to `--prereg`, because the H1-v2 reference routes were built under that
  hash. Amendment 01 adds STMATCH, amendment 02 adds FMM.
- **Timing:** added after the H1-v2 results (11 methods), STMATCH and FMM were available. The
  HTMM configuration is fixed from the H1 dev run, no re-tuning.

## Setup

- **Method:** `HTMM`, a re-implementation of Li, Zhang, Gao (2022) in the code repository
  (`src/hmm_hist/baselines/htmm.py`, `htmm_times.py`; the commit is in the history of the commits
  used for the H1-v2 runs). The authors' original code is not available; the places where the
  original paper is missing or contradictory are recorded in `docs/htmm.md` §3 (choices H1–H11).
- **Configuration:** the `HTMM` entry in the configuration tuned on H1 dev A (500 trips, 24
  configurations), no re-tuning.
  - Porto: `runs/htmm-porto/tune/best.json`,
    sha256 `744681c535cec5c3043debb9b2d600ec78616d679b4ba03c5580ac60ad44bc68`.
  - Selected σ = 10, λ = 1, w_time = 0 (λ and w_time at the grid boundary; w_time = 0 means the
    route is chosen by frequency only).
- **Choices kept:** Eq. 5 as printed in the original paper (no `abs` variant added); no dense
  history added, the same per-level history source as every other method (fixed history design,
  internal decision); historical travel times taken from the `*.ttime.parquet` files already
  built for the 6 levels.
- **Levels:** the 6 levels 30/60/120/180/240/300 s.
- **Trips and reference:** the same union of the two versions and the same pseudo-GT as H1-v2
  (see amendment 01, section 3).
- **Match check before running the test:** re-run 500 dev-B trips with the current code, and
  require an exact row-by-row match with `runs/htmm-porto/tn12` (time columns dropped). If they
  do not match, stop and do not run the test.

## Reporting

- **Comparisons:** `L1 − HTMM`, `HTMM − T-SP`, `HTMM − ST-M`, `HTMM − FP-M`.
  - 6-level mean and per level; cohorts all eligible and long, as for the other methods.
  - Only the trips scored as in the original locked version are used.
  - 95% bootstrap CI over trips (10,000 resamples, seed 0).
  - Read as C2 (lower CI bound positive and estimate ≥ δ = 0.01 for a substantive advantage),
    no multiple-comparison adjustment.
- **Unchanged:** primary contrast, thresholds, cohorts, reference, metrics.
- **In the paper:** write "HTMM (re-implementation)", state that the original code is not
  available, the self-chosen parameters, w_time = 0 after tuning, and that this is an additional
  comparison added after viewing results.
