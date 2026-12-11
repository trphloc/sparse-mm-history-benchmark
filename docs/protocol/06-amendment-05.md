# Amendment 05 — sensitivity of the ranking to an edge-order-aware metric

*English translation of the original document. Parts on the non-public Domain A,
dates and internal references were removed; marked [Domain A part removed] where a passage was
cut. Content is otherwise unchanged.*

- **Committed** before any test run of this amendment. **Decision:** internal decision.
- **Supplements:** the original locked version of the protocol (sha256 `5347659c…`, kept
  unchanged) and amendments 01–04a. The runs still pass the original locked protocol file to the
  scripts.
- **Timing:** added after all results of H1-v2, amendments 01–04a and E5 (E2 in the paper) were
  known (E5 had finished). No score under the order-aware metric exists yet. This is an
  **exploratory analysis**, not a confirmatory test. The primary contrast, thresholds, cohorts,
  reference, configurations and primary metric are unchanged.
- **Reason:** the primary metric (length-based F on the multiset of directed edges) ignores the
  order of edges; two routes with the same edge set but a different order can get F = 1.
  Reviewers at B/A-ranked venues ask for a check that the ranking holds when the metric takes
  order into account.

## Design

- **Trips:** the first 1,000 trips by the `order` column of the seeded cost sample
  `data/h1v2/porto-cost-sample.csv` (a random permutation of the scorable trips of cohort all;
  sha256 Porto `6b0b593314f8bc32…`; [Domain A part removed]). Generated id file:
  `data/h1v2/porto-order-sub1000.csv`. Cohort long is reported on the intersection with ge5
  (descriptive).
- **Methods:** HMM-Shortest (T-SP), HMM-Select (L1), FP-Matching (FP-M), ST-M (Docker FMM image
  v2, configuration as in amendment 01), HTMM. Configurations locked as in H1-v2, no re-tuning.
- **History:** equally sparse as in the primary H1-v2 condition (`H_Δ`, same files). Reference:
  the existing H1-v2 pseudo-reference, not rebuilt.
- **Levels:** 30, 60, 120, 180, 240, 300 s.
- **Reproducibility check:** the length-based F of every (method, trip, level) in the new run must
  match the stored H1-v2 output (absolute difference ≤ 1e-9). If it does not match, stop and
  report.

## Order-aware metric (F by length-weighted LCS)

With the predicted route $\hat R=(\hat e_1,\dots,\hat e_n)$ and the reference $R=(e_1,\dots,e_m)$
as sequences of directed edges in travel order (concatenating the pieces in time order if the
prediction is broken):

$$L_{\rm LCS}(\hat R,R)=\max_{\text{common subsequence }S}\ \sum_{e\in S}\ell(e),$$

computed by dynamic programming
$D_{i,j}=\max\{D_{i-1,j},\,D_{i,j-1},\,D_{i-1,j-1}+\ell(e_j)\,\mathbf 1[\hat e_i=e_j]\}$.
Precision $\pi_o=L_{\rm LCS}/L(\hat R)$, recall $\rho_o=L_{\rm LCS}/L(R)$,
$F_o=2\pi_o\rho_o/(\pi_o+\rho_o)$, and $F_o=0$ when the prediction is empty. The endpoint-edge
convention is as in the primary metric (full length counted). Since a common subsequence is a
sub-multiset of the intersection, $F_o\le F$.

## Quantities and statistics

- Mean F_o by trip; paired contrasts L1 − T-SP, L1 − FP-M, L1 − ST-M, FP-M − T-SP, HTMM − T-SP,
  ST-M − T-SP; mean over the 6 levels and by level; 95% paired bootstrap CI by trip, 10,000
  resamples, seed 0.
- Compared with the same contrasts computed with F on exactly these 1,000 trips: whether the
  ranking by level holds; whether the sign of a contrast changes; whether the L1/FP-M crossover in
  Porto (120–180 s) holds.
- No decision threshold; δ = 0.01 is only a comparison scale.

## Execution

- Code: a new branch in the code repository, adding `order_f` (and optionally saving the
  predicted/reference edge sequences) to the output; tests; merge into main; run from a clean main
  after all E5 runs have finished.
- Run inside a memory-limited scope (systemd user scope with a memory cap and no swap), Docker
  `--memory`. `HMM_HIST_CONFIRM=1` with the original locked protocol file.
- If not finished by a fixed cut-off time that evening, stop; the paper then states that the
  metric ignoring order is a limitation.
