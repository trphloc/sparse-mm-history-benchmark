# Amendment 04 — fixed dense-GPS history (E1), equal-density masks (E5), more analyses (E0b, E3, E4)

*English translation of the original document. Parts on the non-public Domain A,
dates and internal references were removed; marked [Domain A part removed] where a passage was
cut. Content is otherwise unchanged.*

- **Decision:** internal decision (the authors: run E1–E5 after the cost-measurement run; include
  them in the paper; use the old H1-v2 test with an amendment; the remaining defaults follow
  section 2 of the internal plan for the supplementary experiments).
- **Original locked version:** the protocol (sha256 `5347659c…`), kept unchanged. The runs still
  pass the original protocol file to the scripts, because the H1-v2 reference routes were built
  under that hash. Amendments 01–03 add ST-M, FMM, HTMM.
- **Timing:** added after all results of H1-v2, ST-M, FMM, HTMM and the cost measurement were
  known. Every analysis below is an additional comparison made after seeing the results. No
  analysis replaces the primary contrast, thresholds, cohorts, reference or metrics of the
  original locked version.
- **Not done in this amendment:** E2 (independent labels without HMM suggestions) needs a human
  labeler and cannot be done before the deadline. E6 (neural) is out of scope. The manual audit
  of E4 is not done.

## E1 — fixed history from dense GPS

- **Intervention:** a single history for all levels, built with `build_pseudo_gt.py --dt 0`. This
  is the reference HMM (σ = 10 m, β = 50 m, 6 candidates within 50 m, route limit 2d+800 m) run on
  the original GPS of exactly the H1-v2 history trips: same time window,
  `--sample 0 --seed 0 --min-points 5`. The command is identical to the one used to build the
  per-level histories, except that no sparsification is applied. Travel times for HTMM are taken
  from `build_history_times.py` on this history.
  - [Domain A part removed]
  - Porto: `data/pgt/porto-trips-x800-hist-2014-01_2014-04-s0-dense.parquet`.
- **Held fixed:** the graph, the trip set and the pseudo-GT of the H1-v2 test, the 6 levels
  30/60/120/180/240/300 s, D_max = 6,000 m, the evaluator, the dev configurations. No re-tuning.
- **Methods and configurations:**
  - `L1` (HMM-Select), `FP-M`, `EFM-OLD`: the corresponding entries in
    `runs/porto-full/tune/best.json` (Porto, `9e295fd2…`). [Domain A part removed]
  - `HTMM`: `runs/htmm-porto/tune/best.json` (`744681c5…`). [Domain A part removed]
  - T-SP, ST-M, FMM do not use history, so the H1-v2 results are reused.
- **Comparison condition (equally sparse history):** the stored H1-v2 results, i.e.
  `runs/h1v2-porto/confirm/tn12` (L1, FP-M, EFM-OLD) and `confirm/htmm`.
- **Trial run on dev before test:** 500 trips of dev B, 6 levels, with the dense history. This
  step measures time and memory; it is not used to choose methods or configurations. All four
  methods run on test regardless of the dev results. If a run exceeds memory, reduce the number of
  processes rather than drop a method.
- **Estimand:** for each method m, ΔF_hist(m) = F(m, dense) − F(m, equally sparse). Paired by
  trip, computed per level and as the mean over the 6 levels, for cohort all eligible and cohort
  long (≥5 points at every level), only on trips that can be scored as in the original locked
  version.
  - Comparisons between methods in the dense condition: `L1 − T-SP`, `L1 − FP-M`, `L1 − HTMM`,
    `HTMM − T-SP`.
  - Question for reading the results: do the advantage of L1 over T-SP and the L1/FP-M crossover
    interval in Porto (120–300 s) persist when the history is not sparsified?
- **Uncertainty:** 95% paired bootstrap CI by trip, 10,000 resamples, seed 0. No correction for
  multiple comparisons. δ = 0.01 is used as the comparison scale, as for the secondary comparisons
  (lower CI bound > 0 and estimate ≥ δ is called an advantage at the scale). This is an additional
  analysis, not a confirmatory test.

## E5 (E2 in the paper) — uniform sparsity versus block loss, same number of points

- **Trips:** 2,000 trips, drawn at random with seed 20261125 from the scorable trips of cohort
  long (version 2, ≥5 points at every level). The list is stored in
  `data/h1v2/porto-e5-sample.csv`.
- **Density:** for each trip and Δ ∈ {60, 120, 180} s, n is the number of points that the
  interval-based sparsification of H1-v2 keeps at Δ. Every mask of the same trip and Δ keeps
  exactly n real points, always including the first and last points, with no interpolation.
- **Four mask types**, 3 copies each (rep 0–2, seed fixed by trip, type, Δ and rep):
  1. `uniform`: n − 2 target times evenly spaced between the first and last points, each target
     jittered at random by at most ±25% of the step. Take the nearest original point not yet used.
  2. `random`: n − 2 interior points chosen uniformly at random, without repetition.
  3. `block1`: drop one contiguous time block of length 40% of the trip duration. The block start
     is uniform at random in [5%, 55%] of the duration. The n − 2 interior points are placed
     nearly evenly over the remaining time.
  4. `block3`: drop three non-overlapping blocks, each 40%/3 of the duration, at random positions
     in [2%, 98%]. The rest as for `block1`.
  - If the remaining part does not have enough original points to keep n points, that mask is
    dropped and the count is recorded. The masks are stored in the file
    `data/h1v2/porto-e5-masks.parquet` (indices of the kept points), shared by all methods.
- **Methods:** T-SP, L1, FP-M, HTMM (configurations as in E1) and ST-M (entry `ST-M` of
  `runs/plan-a-porto/stm-rt-tune/best.json`, sha256 `151a2b51…`, as in amendment 01; Docker FMM
  image v2). [Domain A part removed] The history is the fixed dense history of E1, so that only
  the query changes.
- **Estimands:**
  - For each method m and Δ: F(m, type) − F(m, uniform), focusing on `block1 − uniform`.
  - Comparisons between methods by type and Δ: `L1 − T-SP`, `L1 − FP-M`, `L1 − ST-M`,
    `HTMM − T-SP`.
  - The F of each trip is the mean over the 3 reps. 95% bootstrap CI by trip (all masks of a trip
    kept in the same cluster), 10,000 resamples, seed 0.
  - Additional description: ΔF by the longest gap of the mask.
- **Trial run:** 50 trips of dev B with the same mask generation, to check the code and measure
  time. Nothing is chosen from its results.

## Analyses on existing results (no new matcher runs)

- **E0b, CI by level:** 95% bootstrap CI by trip for the F of each method at each level, and for
  the contrasts `L1 − FP-M`, `HTMM − T-SP` by level. Report:
  - the first level at which the upper CI bound of F is < 0.90;
  - the crossover interval, only as the interval between two adjacent levels of the grid, not
    called a breakpoint.
- **E3, road-network features:** computed on the reference route of each trip, not on the
  matcher's route.
  - Features: intersection density (nodes with undirected degree ≥ 3 per km of route); share of
    points with an edge that is not on the reference route, nearly parallel (heading difference
    ≤ 20°) and within 30 m; trip length.
  - Three strata by tertile of each feature within the city. Thresholds are computed from the
    feature distribution, without looking at results.
  - Report the paired contrasts `L1 − T-SP`, `L1 − FP-M`, `HTMM − T-SP` by stratum and level, with
    CI. This is a descriptive association, not causal.
- **E4, error classification:** for T-SP, L1, FP-M, HTMM, ST-M, by level. Denominators by
  opportunity.
  - Ratio of predicted to reference length.
  - Share of trips with repeated edges in the prediction.
  - On connecting gaps whose two endpoints are on correct reference edges: share of connecting
    routes that differ from the reference route (wrong intermediate segment).
  - Share of connecting gaps that cannot be connected (broken).
  - Test the hypothesis of low HTMM precision with the length ratio per connecting gap. No manual
    audit.

## Reporting in the paper

- State clearly: amendment 04 was added after seeing all results; it runs on the test set already
  used; the dense history is built with the same reference HMM, so it still depends on the
  reference model family; E2 has not been done.
- Unchanged: primary contrast, thresholds, cohorts, reference, metrics.
