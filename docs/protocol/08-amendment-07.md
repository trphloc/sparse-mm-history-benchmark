# Amendment 07 to the protocol: scoring E1 (dense history) against the blind human labels

*English translation of the original document. Parts on the non-public Domain A,
dates and internal references were removed; marked [Domain A part removed] where a passage was
cut. Content is otherwise unchanged.*

- **Commit rule:** this file is committed and pushed on its own **before** any run of this
  amendment is run or scored. The exact commit time is recorded in git.
- **Decision:** approved by the authors: continue E1 with the blind labels, on exactly the sample
  of amendment 06. [Domain A part removed] Labels are not edited; the labeling author decided to
  keep Porto label #19 unchanged.
- **Supplements:** the original locked protocol (sha256 `5347659c69d142d9…`, unchanged),
  amendments 04/04a (E1, internal decisions) and amendment 06 (blind labels, internal
  decisions). Runs still pass the original locked protocol to `--prereg`.
- **Timing and nature:** written **after** all results of H1-v2, E1 (the E1 report), E5 (E2 in
  the paper) and the amendment 06 results were known (Porto; [Domain A part removed]). No run of
  this amendment had been run or scored. This is an **exploratory analysis**, not a confirmatory
  test.
- **Unchanged:** graph, map, configurations (locked, not re-tuned), cohorts, dense reference
  (H1-v2 pseudo-reference), dense history of E1 (not rebuilt), primary metric (length-based F),
  the 6 levels of Δ, labels and sample of amendment 06.

## 1. Question

The E1 report (sections 4–5) concludes: the ranking among history-using methods depends on how
the history is built, and FP-M gains most from the dense history. Recorded limitation: the dense
history is built with the reference HMM itself, so a method that copies historical routes may
only reproduce the choices of the reference model. This amendment checks whether those
statements still stand when scored against the blind human labels, which are independent of
every matcher.

## 2. Sample and labels

- Exactly the 300 trips of amendment 06: `data/h1v2/porto-e2-blind300.csv` (`39ed8ec8…`).
  [Domain A part removed] The id list is not rebuilt.
- Labels: `labels/e2-blind-porto/<labeler>/`, used as they are.
- **Label check (gate):** the labels must be identical to those used when scoring amendment 06.
  Check: the per-trip label-based F of the dense reference, and the label-based F of T-SP, L1,
  FP-M, HTMM, ST-M under the same-sparsity history on every (trip, level), must match the
  amendment 06 output (`runs/h1v2-porto/amend06/score/main-{ref,trip}-scores.parquet`) exactly.
  If not, **stop** and report.
- `U`/`K` rule as in amendment 06 section 3: drop `U` (−1), score on known edges; `K` edges are
  known edges. **Primary analysis:** all 300 trips. **Sensitivity:** only trips with no `U` and
  no `K` (Porto 259).

## 3. Runs

- **Dense history (E1):** `data/pgt/porto-trips-x800-hist-2014-01_2014-04-s0-dense.parquet`
  (`3b732fb2…`), [Domain A part removed], with the travel times built for HTMM. One history for
  all levels (`--hist`).
- **History-using methods, dense history:** FP-M, EFM-OLD, HTMM, L1 (HMM-Select). E1
  configurations saved in `runs/h1v2-porto/e1/`:
  - `e1-configs.json` (L1, FP-M, EFM-OLD; Porto `984bcffd…`);
  - `e1-htmm-configs.json` (HTMM; `5e68ade6…`).
  - 6 levels 30/60/120/180/240/300 s, `--dmax 6000`, `--save-routes`, reference
    `data/pgt/porto-x800-test-h1v2-union15k.parquet`, `--ids-from` the id file of section 2.
  - L1 runs on all 300 trips (the saved E1 runs ran dense L1 only on a 2,000-trip subsample,
    internal decision).
- **Methods without history:** T-SP and ST-M take their routes from
  `runs/h1v2-porto/amend06/{main,stm}` (reproduced in amendment 06), not rerun.
- **Same-sparsity history (to compute the change):** T-SP, L1, FP-M, HTMM, ST-M are taken from
  amendment 06. EFM-OLD has no same-sparsity routes yet (amendment 06 did not run EFM-OLD), so
  **one extra EFM-OLD run** is made with the H1-v2 same-sparsity history $H_\Delta$
  (`--hist-pattern`), with the EFM-OLD configuration in `e1-configs.json` (the same `EFM-OLD`
  entry of `best.json` that was used for `confirm/tn12`).
- **Reproduction check (gate):** the reference-based F of every (method, trip, level) in the new
  runs must match the saved output, absolute difference ≤ 1e-9; if not, **stop, do not score
  against the labels**, and report.
  - FP-M, EFM-OLD dense: `runs/h1v2-porto/e1/test-fp`, all trips.
  - HTMM dense: `e1/test-htmm`, all trips.
  - L1 dense: `e1/test-l1sub`, only on trips in `data/h1v2/porto-e1-l1sub2000.csv` (Porto
    46/300 trips). The other trips of dense L1 are new runs with no counterpart.
  - EFM-OLD same-sparsity: `confirm/tn12`, all trips.
  - Reused amendment 06 routes: checked again against `confirm/{tn12,stm,htmm}` as in
    amendment 06.
  - `route_ref` is identical on every row of the same trip (both dense and same-sparsity runs).

## 4. Quantities

Notation: m·D is method m with the dense history; m (no suffix) is with the same-sparsity
history. Every quantity is computed against the reference and against the labels, by level and
averaged over the 6 levels, paired by trip; $B_{AB}$ = (against reference) − (against labels).

- **(a) Change due to history**, $G_m = F(m\cdot D) - F(m)$, same trip, for
  m ∈ {FP-M, EFM-OLD, HTMM, L1}. $B_{AB} > 0$: the reference exaggerates the gain from the dense
  history.
- **(b) Contrasts under the dense history:** L1·D − T-SP, L1·D − FP-M·D, FP-M·D − T-SP,
  L1·D − HTMM·D, HTMM·D − T-SP, EFM-OLD·D − T-SP, L1·D − EFM-OLD·D.
- **(c) Ranking under the dense history** of the 6 methods (T-SP, ST-M, L1·D, FP-M·D,
  EFM-OLD·D, HTMM·D) by mean F at each level, by the two sources: whether identical; which pairs
  flip sign, which pairs flip sign with a CI that excludes 0 on both sides. Together with the
  ranking under the same-sparsity history of the same 6 methods (no suffix) for comparison.
- **(d) The paper's main statements on E1:**
  1. "FP-M gains most from the dense history": $G_{\rm FP\text{-}M} - G_m$ for
     m ∈ {L1, HTMM, EFM-OLD}, by the two sources, with $B_{AB}$; and the order of the four
     $G_m$ by the two sources. This statement **still stands against the labels** when all three
     label-based differences (mean over 6 levels) have a positive CI. A $B_{AB}$ of
     $G_{\rm FP\text{-}M}$ with a CI that excludes 0 and is positive means that part of the gain
     comes from building the history and the reference the same way (E1 limitation, section 5 of
     the E1 report).
  2. "The ranking among history-using methods depends on how the history is built": compare the
     ranking (c) under the dense history with that under the same-sparsity history, against the
     labels; and the $B_{AB}$ of the difference-of-differences
     (L1 − FP-M)·D − (L1 − FP-M) = $G_{\rm L1} - G_{\rm FP\text{-}M}$ (already in d.1).
- **Statistics, reading:** as in amendment 06 section 4. 95% paired bootstrap CI over trips,
  10,000 resamples, seed 0; a trip missing any cell is dropped and counted; no multiple-comparison
  correction. δ = 0.01 is only a scale. "Insensitive to the human labels at scale δ" only when
  the CI of $B_{AB}$ lies entirely within (−δ, +δ); a CI that excludes 0 is "deviation"; a cell
  both within ±δ and excluding 0 is recorded as "within ±δ but with a small deviation"; otherwise
  "inconclusive".
- No secondary mask part.

## 5. Execution

- New code in the code repository, with tests: `scripts/e1_blind.py` (merges the dense,
  same-sparsity and amendment 06 routes; reproduction check and label check; scoring and tables;
  reuses functions of `scripts/e2_blind.py` without modifying that file) and
  `scripts/e1_blind.sh` with parameter `CITY`. [Domain A part removed: run order.]
- The amendment 07 check script is committed and not modified, `src/` is clean, and no
  cost-measurement run (`time_methods`, `h1v2_cost`) is active before each run. Run with
  `HMM_HIST_CONFIRM=1 --test --prereg <original locked protocol>`, `.venv/bin/python` inside
  a scope with a memory cap and no swap. No Docker needed (ST-M is
  reused).
- Output in `runs/h1v2-porto/amend07/`. Trip-level data are not committed to the project notes
  repository; the report and its accompanying folder hold aggregate numbers only.
- The results of this run are not committed until the authors have read them.
