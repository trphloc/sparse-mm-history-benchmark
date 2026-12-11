# Amendment 01 — adding STMATCH to H1-v2

*English translation of the original document. Parts on the non-public Domain A,
dates and internal references were removed; marked [Domain A part removed] where a passage was
cut. Content is otherwise unchanged.*

- **Timing:** this file was committed before the STMATCH run read the test month.
- **Original locked version:** the protocol, sha256 `5347659c…`. The original is kept unchanged,
  not edited, because the H1-v2 reference routes were built under its hash. The STMATCH run still
  passes the original to `--prereg`; this amendment file is the basis for the addition.
- **Decision:** internal decision. The authors: "ok, run stmatch for h1-v2", after asking
  "FMM/STMATCH (not in this round): why did you leave these 2 algorithms out".

## 1. Reason

- The H1-v2 plan had STMATCH and FMM in the list of methods.
- When writing the original locked version, Claude kept only the 11 methods in `best.json` and
  wrote "FMM/STMATCH are not run in this round". Claude decided this on its own, without asking
  the authors.
- This amendment adds STMATCH. FMM is still not run.

## 2. Nature

- STMATCH is added after the H1-v2 results of the 11 methods had been seen. This is recorded for
  transparency about timing; **STMATCH is not downgraded to a descriptive-only result** (the
  authors, see section 5).
- The STMATCH configuration is fixed from the H1 dev run, not adjusted to test results.
  Therefore the STMATCH numbers do not depend on having seen the results of the other methods.
- C1–C3, the sample, the reference and the measurement of the original locked version are not
  changed.

## 3. Setup

- **Method:** `ST-M` = `stmatch` of the FMM library, run in a Docker image.
- **Configuration:** the ST-M configuration tuned on the H1 dev set (second tuning round,
  Plan A) is taken as is, no re-tuning.
  - Porto: `runs/plan-a-porto/stm-rt-tune/best.json`,
    sha256 `151a2b5183b4cc1a064487c9a72cc9d6ed924830d697cf8c4855f28e9b173ab6`.
  - Only the `ST-M` entry of the file above is used.
- **Levels:** 30, 60, 120, 180, 240, 300 s; `--dmax 6000`; history per level as in H1.
- **Trips and reference:** exactly the union of the two versions and the reference routes
  already built for H1-v2, not rebuilt.
  - Porto: `data/h1v2/porto-test-union-15k.csv` (sha256 `6c6e45e0…`); pseudo-GT
    `data/pgt/porto-x800-test-h1v2-union15k.parquet` (sha256 `5d48192a…`).
- **Pre-check:** a trial run on 500 dev-B trips (`runs/stm-trial/`). The results are identical
  to the earlier dev run (3,000 rows, largest F difference 0).

## 4. Reporting

For each version, on the same trips scored as in the original locked version:

- Mean F over the 6 levels for ST-M.
- `L1 − ST-M` and `ST-M − T-SP`: paired differences, 95% bootstrap CI over trips (10,000
  resamples, seed 0).
- Per-level results.
- Add an ST-M column to the per-level F table (section 8 of the results report).

`L1 − ST-M` is read under the same rule as C2 of the original locked version: "better" if the
lower bound > 0 and the estimate ≥ δ = 0.01; "worse" if the upper bound < 0; otherwise
"inconclusive".

## 5. History

1. Created and committed (sha256 `27826b38…`). The STMATCH run started after it, with this
   version.
2. Dropped the rule "added after viewing, therefore descriptive only"; `L1 − ST-M` read as C2.
   Run setup unchanged. The authors: "Please drop the principle that what was seen is only
   descriptive. I am doing a research experiment, so I need an overall view. Seeing before or
   after is the same."
