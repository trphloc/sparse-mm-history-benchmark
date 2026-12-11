# Amendment 02 — adding FMM to H1-v2

*English translation of the original document. Parts on the non-public Domain A,
dates and internal references were removed; marked [Domain A part removed] where a passage was
cut. Content is otherwise unchanged.*

- **Decision:** internal decision (the authors: "please run the computation and also run FMM").
- **Original locked version:** the protocol (sha256 `5347659c…`), kept unchanged. The run still
  passes the original to `--prereg`, because the H1-v2 reference routes were built under that
  hash. Amendment 01 adds STMATCH.
- **Timing:** added after the H1-v2 and STMATCH results were available. The FMM configuration is
  fixed from the H1 dev run.

## Setup

- **Method:** `FMM` of the FMM library (Yang & Gidófalvi), in a Docker image.
- **Configuration:** the `FMM` entry in the configuration tuned on the H1 dev set (Plan A, second
  tuning round), no re-tuning.
  - Porto: `runs/plan-a-porto/fmm-rt-tune/best.json`,
    sha256 `e76a2fa26de8dafd169ad9ba5c6f88ae0287cc35bae567cb2e8d07fd82b383f1`.
- **Levels:** only the levels covered by the 2 km UBODT table, as in H1: Porto 30/60 s. The
  original rule is in amendment 03 of the H1 protocol (internal document).
- **Trips and reference:** the same union of the two versions and the same pseudo-GT as H1-v2
  (see amendment 01, section 3).
- **Trial run:** 500 dev-B trips, 48 workers (`runs/fmm-trial/`).
  - Results identical to the earlier dev run: Porto 1,000 rows.
  - Lowest free RAM 79 GB.

## Reporting

- **Comparisons:** `L1 − FMM`, `FMM − T-SP`, `ST-M − FMM`.
  - Computed on the mean over the levels that FMM can run and per level.
  - Only the trips scored as in the original locked version are used.
  - 95% bootstrap CI over trips (10,000 resamples, seed 0).
  - `L1 − FMM` is read as C2, with δ = 0.01.
- **6-level mean:** FMM has none, because levels are missing. FMM is not put into the 6-level
  column.
