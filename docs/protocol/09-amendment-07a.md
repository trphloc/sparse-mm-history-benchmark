# Amendment 07a to the protocol: blind-label scoring of the remaining H1-v2 methods (main condition)

*English translation of the original document. Parts on the non-public Domain A,
dates and internal references were removed; marked [Domain A part removed] where a passage was
cut. Content is otherwise unchanged.*

- **Commit rule:** this file is committed and pushed on its own **before** any run of this part
  is run or scored. The exact commit time is recorded in git.
- **Decision:** added by the authors after amendment 07 (E1 with the blind labels) had been
  committed. Because amendment 07 was already committed, the addition became a separate
  amendment 07a.
- **Supplements:** the original locked protocol (sha256 `5347659c69d142d9…`, unchanged),
  amendments 02 (FMM), 06 (blind labels) and 07. Runs still pass the original locked protocol to
  `--prereg`.
- **Timing and nature:** written after all H1-v2 results (11 methods, ST-M, FMM, HTMM) and the
  amendment 06 results were known (Porto; [Domain A part removed]). At the time of writing, the
  E1 run of amendment 07 was in progress [Domain A part removed] and not yet scored. No run of
  07a had been run or scored. This is an **exploratory analysis**.
- **Unchanged:** graph, map, configurations (locked, not re-tuned), cohorts, dense reference,
  same-sparsity history $H_\Delta$ of the main condition, primary metric (length-based F), the 6
  levels of Δ, labels, the 300-trip sample and the `U`/`K` rule of amendment 06.

## 1. Question

Amendment 06 scored only 5 methods (HMM-Shortest, HMM-Select, FP-M, ST-M, HTMM). This part
scores the remaining methods of the paper's table against the blind labels, in the same main
condition, to learn whether their contrasts and ranking hold when scored against labels that are
independent of the matcher.

## 2. Sample, labels, label gate

- Exactly the 300 trips of amendment 06 (`data/h1v2/porto-e2-blind300.csv` `39ed8ec8…`;
  [Domain A part removed]), labels as they are (Porto #19 kept unchanged, as decided by the
  labeling author).
- **Label check (gate):** as in amendment 07 section 2. The label-based F of the reference per
  trip and of the 5 amendment 06 methods must match the amendment 06 output exactly; if not,
  stop.
- Primary analysis: 300 trips. Sensitivity: drop trips with `U` or `K` (Porto 259).

## 3. Runs

- **New methods, same-sparsity history $H_\Delta$, 6 levels, `--save-routes`:**
  - HMM-KShortest (`T-K`, the 3-shortest-paths control), HMM-Candidates (`L0`), HMM-Fixed
    (`L2`), HMM-Fixed+τ (`L2tau`), HMM-Support (`L3`), HMM-SupportExp (`Lalt`), `GREEDY-SP`,
    EFM (`EFM-OLD`).
  - Configuration: the corresponding entries of `runs/porto-full/tune/best.json` (Porto,
    `9e295fd2…`); [Domain A part removed]; checked to match the configurations in the
    `confirm/tn12` manifest.
  - Host, `.venv/bin/python` in a scope with a 40G memory cap, no swap, 30 processes.
- **FMM:** the FMM Docker image (`hmm-hist-fmm` in this repository; tag `latest`, id
  `f8bb341b…`, the image of `scripts/h1v2_fmm.sh` that produced `confirm/fmm`), its own
  `--memory`, configuration `runs/h1v2-porto/fmm-configs.json` (`4992f32c…`). Only the FMM
  levels evaluated in amendment 02: Porto 30/60 s [Domain A part removed]. Run after the host run
  has finished.
- **Reused:** T-SP, L1, FP-M, HTMM (`amend06/main`) and ST-M (`amend06/stm`).
- **Reproduction check (gate):** the reference-based F of every new (method, trip, level) must
  match the saved H1-v2 output (`confirm/tn12`; FMM: `confirm/fmm`), difference ≤ 1e-9; reused
  routes are checked as in amendment 06 (`confirm/{tn12,stm,htmm}`). `route_ref` is identical on
  every row of the same trip. If a check fails, **stop, do not score against the labels**, and
  report.
- **Resources:** runs in parallel with amendment 07. The two host runs together stay within about
  100 GB and about 80 processes (the E1 run in progress has lowered its cap to 55G, 20
  processes). Check free memory before running. [Domain A part removed: run order.] Do not run
  while a cost-measurement run is active.

## 4. Quantities

- F (and $F_o$) of each method against the reference and against the labels, by level and
  averaged over the 6 levels.
- For each method X other than T-SP and L1 (the 8 new methods, plus FP-M, ST-M, HTMM to complete
  the table): contrasts **X − T-SP** and **L1 − X**, by the two sources, with $B_{AB}$.
- FMM: the contrasts above at each level FMM has and averaged over those levels (not merged into
  the 6-level average, as in amendment 02).
- **Ranking** by the two sources: 13 methods (the 11 of H1-v2, ST-M, HTMM) at each level; plus
  FMM at the levels FMM has. Whether identical; pairs that flip sign; pairs that flip sign with a
  CI that excludes 0 on both sides.
- **Statistics, reading:** as in amendment 06 section 4 and amendment 07 section 4 (paired
  bootstrap over trips, 10,000 resamples, seed 0; δ = 0.01 is only a scale; "insensitive at
  scale δ" when the CI of $B_{AB}$ lies entirely within ±δ, a CI that excludes 0 is
  "deviation", a cell both within ±δ and excluding 0 is recorded as "within ±δ but with a small
  deviation", otherwise "inconclusive"; a trip missing a cell is dropped and counted; no
  multiple-comparison correction).

## 5. Execution

- New code in the code repository, with tests: `scripts/rest_blind.py` (merges routes, the two
  gates, scoring and tables; reuses functions of `e2_blind.py` and `e1_blind.py` without
  modifying those files) and `scripts/rest_blind.sh` with `CITY`. Output in
  `runs/h1v2-porto/amend07a/`.
- The amendment 07a check script is committed and not modified, `src/` is clean, no
  cost-measurement run is active. `HMM_HIST_CONFIRM=1 --test --prereg <original locked protocol>`.
- Trip-level data are not committed to the project notes repository. The report is merged with
  the amendment 07 report or kept separate; results are not committed until the authors have read
  them.
