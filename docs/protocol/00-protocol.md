# Protocol — H1-v2: re-testing H1 on unseen test trips (two versions, 15,000 trips)

*English translation of the original document. Parts on the non-public Domain A,
dates and internal references were removed; marked [Domain A part removed] where a passage was
cut. Content is otherwise unchanged.*

*The sha256 recorded as `prereg_sha256` in run manifests is that of the original document, not
of this translation.*

- **Locking:** the protocol is locked before the test-month data are read by the pipeline and
  before any method is run on the trips below.
- **Decisions (internal):** H1-v2 reuses the H1 split, excludes trips whose results were already
  seen, keeps the H1 configuration, keeps GPS anomalies plus a secondary analysis; mean over the
  6 levels (internal question 4, option D; question 4b, option 3); a version containing only
  trips with ≥ 5 points at all 6 levels; two versions, 15,000 trips per version.
- **Nature:** a retrospective evaluation on unseen trips of test months that had already been
  opened (Porto 06/2014). This is not a new temporal holdout. Results are reported separately,
  not pooled with H1, not counted twice.

## 1. Data and trip selection

Porto:

- **History:** 01–04/2014, per-level files
  `data/pgt/porto-trips-x800-hist-2014-01_2014-04-s0-dt{v}.parquet` (as in H1).
- **Test month:** 06/2014.
- **H1 trips whose results were seen (excluded):** 592: window 567 + 25 hand-labelled;
  `data/h1v2/porto-h1-seen-test-trips.csv`
  sha256 `fa43f5e88f0b6d5e91a43acad4cc338845671ef05c81fde1393743d0af7ee54c`.
- **Manifest of all trips** (valid under the H1 rules: start within the month, n ≥ 5; random
  ranking with seed 20261121): 147,105 trips; `data/h1v2/porto-test-manifest-all.csv`
  sha256 `4a19c7cf36a8b2df913d8e712c59685af1c60ec4dc422ed8e6a84777c4a27747`.
- **Manifest of trips with ≥ 5 points at all 6 levels** (same ranking, `rank_all` = rank in the
  manifest of all trips): 32,500; `data/h1v2/porto-test-manifest-ge5.csv`
  sha256 `2df8cb0f08f8db52b5119752a0b9006e0cd54eb5cc991a8fb239aef26757c899`.
- **Version 1 — "as H1":** `rank < 15000` in the manifest of all trips.
- **Version 2 — "≥ 5 points":** `rank < 15000` in the ≥ 5 points manifest.
- **Union of the two versions** (references built and methods run once): 26,660
  (intersection 3,340); `data/h1v2/porto-test-union-15k.csv`
  sha256 `6c6e45e0f12b6596467ac59c38f0ad79a488e7d84824026f9f78f52aa862edd7`.

[Domain A part removed]

The manifests are created with `scripts/h1v2_manifest.py` from the input trip files only (no
pseudo-GT, no results). The files in `data/` are not committed because they contain trip IDs;
the hashes above are the evidence of the lock.

## 2. Reference, configuration and methods

- **Pseudo-GT:** `scripts/build_pseudo_gt.py` as in H1 (HMM on dense GPS, `route_extra` 800 m,
  the H1 map), run on the union of the two versions, `--prereg` is this file.
- **Broken or missing reference trips:** recorded as `unknown`, counted in the denominator
  (intention to evaluate), not replaced by other trips. **There is no stopping rule** based on
  the broken rate; the rate is reported.
- **Configuration:** keep the H1 `best.json` unchanged, no re-tuning. Porto
  `runs/porto-full/tune/best.json`
  sha256 `9e295fd200077ab24d5d34baa4b4de3c0f290b077feb29117ce5aaabe2defcf1`.
- **Methods:** all 11 methods in `best.json` as in H1 (T-SP, T-K, L0, L1, L2, L2+τ, L3, L-alt,
  GREEDY-SP, EFM-OLD, FP-M). FMM/STMATCH are not run in this round.
- **Levels:** 30, 60, 120, 180, 240, 300 s; `--dmax 6000`; history thinned per level as in H1.
- **Code:** the code commit is recorded in the run manifest, `dirty: false`.

## 3. Primary quantity and comparisons

For each version, on the selected trips that have a usable reference:

- **Primary quantity:** length-based F, averaged per trip with equal weights over the 6 levels;
  paired difference; 95% bootstrap CI over trips, 10,000 resamples, seed 0.
- **C1:** `L1 − T-SP`. Statistically met when the lower CI bound > 0; substantively met when in
  addition the estimate ≥ δ = 0.01.
- **C2:** `L1 − FP-M`, read as in H1: "better" if the lower bound > 0 and the estimate ≥ δ;
  "worse" if the upper bound < 0; otherwise "inconclusive".
- **C3:** `L3 − L2`, a check of a negative result (expected ≈ 0).
- Descriptive: `L2 − T-SP`, `L3 − T-SP`, `L1 − EFM-OLD`, `FP-M − T-SP`.
- No multiple-comparison correction; C1 is the primary comparison, the other comparisons are
  read as descriptive.

## 4. Pre-declared secondary results

1. Mean over 5 levels, dropping 30 s (internal decision, question 4b).
2. Per level.
3. Bootstrap by vehicle-day clusters for C1–C3.
4. Drop trips with a GPS gap > 300 s or an implied speed > 200 km/h.
5. Groups by the number of points remaining at 300 s: 2 / 3–4 / 5 / 6–7 / ≥ 8.
6. Version 1: additional groups ≥ 3 points and ≥ 5 points at all 6 levels.
7. Broken-route rate per method and level.
8. Comparison with H1 (descriptive): recompute the H1 results on the 500 H1 test trips, both the
   full set and the subset with ≥ 5 points at all 6 levels, placed next to H1-v2.

Analysis with `scripts/h1v2_report.py`.

## 5. Run order

1. Commit this file and the code before the pipeline reads the test month.
2. `HMM_HIST_CONFIRM=1`: build the pseudo-GT for the union of the two versions, then
   `run_real.py --test --prereg <this file> --ids-from <union>` with the configuration in
   section 2.
3. Analyse only after both cities (Porto and Domain A) have finished running. Do not change the
   configuration, sample or quantities after seeing results; every change must be recorded as an
   amendment with date, time and reason.

## 6. History

| Change |
|---|
| Created the locked version before running the test |
