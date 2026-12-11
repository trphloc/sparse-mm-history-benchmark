# Amendment 06 to the protocol: re-scoring against blind human labels (E2 blind labels)

*English translation of the original document. Parts on the non-public Domain A,
dates and internal references were removed; marked [Domain A part removed] where a passage was
cut. Content is otherwise unchanged.*

- **Commit rule:** this file is committed on its own **before** any method, or the dense
  reference, is scored against the blind labels. The exact commit time is recorded in git.
- **Decisions (internal):** blind labeling from raw GPS; sample size 300 per domain, fixed
  presentation order, stopping rule, `K` mark. The run was assigned by the authors.
- **Supplements:** the original locked protocol (sha256 `5347659c69d142d9…`, unchanged) and
  amendments 01–05. Runs still pass the original locked protocol to `--prereg`.
- **Timing and nature:** added after all results of H1-v2, amendments 01–05, E5 (E2 in the paper)
  and the route-search limit check (review B) were known. [Domain A part removed: the Domain A
  labels had been completed before this file was written.] At commit time, no score against the
  blind labels had been computed; only the structure of the labels had been counted (status,
  number of trips with `K` or `U`). This is an **exploratory analysis**, not a confirmatory test.
- **Unchanged:** primary contrast, thresholds, cohorts, configurations (locked, not re-tuned),
  dense reference (the existing H1-v2 pseudo-reference, not rebuilt), primary metric
  (length-based F), the 6 levels of Δ.

## 1. Labels

- Tool `label_server.py` in blind mode (version 4) in the code repository: it shows only the raw
  GPS points and the road segments around the trip, with no suggested route from any method. The
  labeler (one author) builds the whole route. [Domain A part removed] Auto-joining by shortest
  path between two edges chosen by the labeler is allowed and must be checked.
- Edge ids follow the road graph [Domain A part removed: graph file name and hash]; its sha256
  matches the `graph_sha256` field of every label file.
- Label files: `labels/e2-blind-<city>/<labeler>/<trip_id>.json`, `mode: "blind"`,
  `initial_route: []`.
- Two marks in a label route:
  - `K` (`uncertain_edges`): an edge that was chosen but is uncertain. [Domain A part removed]
  - `U` (code `-1` in `route`): a stretch where the road cannot be determined (for example the
    vehicle drives where the graph has no edge). [Domain A part removed]

## 2. Sample and stopping rule (internal decisions)

- **Presentation order:** permutation `random.Random("order-" + ORDER_KEY)` of the tasks in
  `labels/e2-blind-<city>/sample.json`. [Domain A part removed: the Domain A task list, its
  count, the order it was drawn from and the file hashes.] (Seed of that draw: 20261125, cohort
  *all* of H1-v2, trips with a scorable reference.)
- **Analysis sample:** the **first N consecutive** trips in the saved presentation order up to
  the cut-off. [Domain A part removed: Domain A N and its id file.]
- A trip in this leading block that is saved as "cannot be labeled" still counts in N, is not
  scored, and is counted and reported separately. [Domain A part removed]
- [Domain A part removed: cohort counts of the Domain A sample.]

## 3. Scoring rule against the labels

- Drop the `-1` (`U`) entries from the label edge sequence, then score on **known edges** (as in
  `eval_labels.py`). `K` edges are still known edges and are scored.
- **Primary analysis:** all N trips. **Sensitivity analysis:** only trips with no `U` and no
  `K`. Report separately the number of trips with `U`/`K` and the length share of `K`.
  [Domain A part removed: Domain A counts.]
- Reason for using all N trips as primary: it keeps the ordered-sample rule exactly (hard trips
  are not dropped). Scoring on known edges lowers the precision of every route (the reference
  included) on `U` stretches; the effect is shared by all methods, so contrasts are little
  biased, but the version without `U`/`K` trips is still reported.
- Metric: length-based F (primary metric, multiset of directed edges, `length_prf`), together
  with $F_o$ (length-weighted LCS, amendment 05). End-edge convention as in the primary metric.

## 4. Primary analysis: H1-v2 main condition

- **Runs:** T-SP (HMM-Shortest), L1 (HMM-Select), FP-M, HTMM (host) and ST-M (Docker), with the
  locked H1-v2 configurations (the same configuration files as amendment 05:
  `runs/h1v2-<city>/amend05/main-configs.json`, `stm-configs.json`; [Domain A part removed:
  hashes]). Same-sparsity history $H_\Delta$ as in the main condition, 6 levels
  30/60/120/180/240/300 s, `--dmax 6000`, `--save-routes`, reference
  `data/pgt/<city>-x800-test-h1v2-union15k.parquet` [Domain A part removed: hash].
- **ST-M image:** uses the FMM Docker image (`hmm-hist-fmm` in this repository; tag `latest`,
  id `f8bb341b…`), which is the image that produced the H1-v2 ST-M output (`h1v2_stm.sh`) and
  was reproduced exactly in amendment 05. Amendment 05 wrote `:v2`, but the script runs the
  untagged image; corrected here. The secondary part (section 5) uses `:v2`, as E5 did.
- **Reproduction check (gate):** the reference-based F of every (method, trip, level) in the new
  run must match the saved H1-v2 output (`confirm/{tn12,stm,htmm}`), absolute difference
  ≤ 1e-9. If not, **stop, do not score against the labels**, and report. Additional check:
  `route_ref` is identical on every row of the same trip.
- **Quantities:**
  1. Dense reference against the human labels: P, R, F, $F_o$ (mean, median, 10th percentile,
     share of trips with F = 1 and with F < 0.9).
  2. F (and $F_o$) of each method against the human labels and against the reference, by level
     and averaged over the 6 levels.
  3. Paired contrasts L1 − T-SP, L1 − FP-M, L1 − ST-M, L1 − HTMM, FP-M − T-SP, HTMM − T-SP, by
     level and averaged over the 6 levels, against the human labels and against the reference.
  4. $B_{AB}(\Delta) = [F_A^{\rm ref} - F_B^{\rm ref}](\Delta)
     - [F_A^{\rm hum} - F_B^{\rm hum}](\Delta)$ for each contrast above.
  5. Ranking of the 5 methods by mean F at each level, by human labels versus by reference:
     whether it is identical; which pairs flip sign, and which pairs flip sign with a CI that
     excludes 0 on both sides.
- **Statistics:** 95% paired bootstrap CI over trips, 10,000 resamples, seed 0. A trip missing
  any (method, level) cell is dropped from the contrast table and counted. No multiple-comparison
  correction.
- **Reading (from the E2 plan):** δ = 0.01 is only a comparison scale, not a decision threshold.
  "The conclusion is insensitive to the human labels at scale δ" only when the CI of $B_{AB}$
  lies entirely within (−δ, +δ). If the CI excludes 0, record a deviation by label source.
  Otherwise record it as inconclusive. Not significant does not mean no deviation.

## 5. Secondary analysis: uniform versus block1 masks (E5) against the human labels

- **Only if** the E5 masks are deterministic per trip: regenerating the masks with `masks_for`
  of `scripts/e5_masks.py` (seed 20261125) for the trips shared with the E5 sample
  (`data/h1v2/<city>-e5-sample.csv`) must match the saved masks
  (`data/h1v2/<city>-e5-masks.parquet`, all 36 masks per trip) exactly. [Domain A part removed:
  number of shared trips and hash.] If not, drop the secondary part and report.
- **Trips:** the cohort ge5 trips within N. [Domain A part removed] Types `uniform` and `block1`,
  Δ = 60/120/180 s, 3 replicates per cell (18 masks per trip). The F of each trip is the mean
  over the 3 replicates, as in E5.
- **Runs:** the same 5 methods, E5 configuration (identical to the section 4 configuration), the
  fixed dense history of E1 [Domain A part removed: file name and hash], ST-M Docker
  image `:v2`.
- **Reproduction check:** on the trips shared with the E5 sample, the reference-based F must
  match the saved E5 output (≤ 1e-9; L1 only on trips in `<city>-e5-l1sub500.csv`). If not, stop
  the secondary part and report.
- **Quantities:** contrasts L1 − FP-M and HTMM − T-SP by type and Δ; the block1 − uniform
  difference of those contrasts; the block1 − uniform F of each method; each against the human
  labels and against the reference, with $B_{AB}$. Statistics as in section 4.
- **Limitation:** small n [Domain A part removed], wide CIs. Descriptive only.

## 6. Execution

- New code in the code repository, with tests: `scripts/e2_blind.py` (builds the id list from
  the presentation order and checks the stopping rule; generates masks for an id list; scores
  saved routes against the labels and computes the tables), `scripts/e2_blind.sh` with parameter
  `CITY` (Domain A or Porto). The code repository is not committed unless the authors say so;
  the report records the dirty state and the sha256 of the scripts.
- The amendment 06 check script is committed and not modified before running. Run with
  `HMM_HIST_CONFIRM=1 --test --prereg <original locked protocol>`, `.venv/bin/python` inside
  a scope with a memory cap and no swap; ST-M through Docker
  `--memory`. Do not run concurrently with a cost-measurement run (`time_methods`, `h1v2_cost`).
- [Domain A part removed: Domain A trip-level data are kept out of the project repository; the
  report has aggregate numbers only.]

## 7. Porto

- Same design as sections 2–6 with `CITY=porto`, once the labeling author reports that labeling
  is done (target 300 trips in `labels/e2-blind-porto/`, presentation order
  `random.Random("order-" + ORDER_KEY)` over 300 tasks from `data/h1v2/porto-e2-sample.csv`,
  sha256 `822c45ce…`). The cut-off is the moment the labeling author reports completion; N is
  the number of leading consecutive trips saved at that moment, recorded in the report.
- Stretches not present in the 2014 OSM graph are marked `K` (or `U`); scored as in section 3.
- The Porto secondary part uses the Porto E5 masks and output (`data/h1v2/porto-e5-masks.parquet`,
  sha256 `76b93527…`) for the reproduction check.
- Porto is not scored on partial labels unless the authors decide so; if it is, it is clearly
  marked as a preview.
