# Amendment 04a — subsample for HMM-Select (L1) with dense history in E1 and E5

*English translation of the original document. Parts on the non-public Domain A,
dates and internal references were removed; marked [Domain A part removed] where a passage was
cut. Content is otherwise unchanged.*

- **Decision:** internal decision (the authors: "OK, please fetch the dev information for me.
  Then do as you proposed").
- **Supplements:** amendment 04 (kept unchanged). The runs still pass the original locked
  protocol file to the scripts.
- **Reason:** the `test-l1` run of E1 (L1 with dense history on the full H1-v2 test trip set) ran
  about 8 times slower than expected. Porto had finished only 6,864/137,286 jobs after 140 minutes
  (5%, estimated about 44 hours); [Domain A part removed]. This would not finish before the
  paper's submission deadline. E5 (E2 in the paper) also needs L1 on 72,000 jobs.
- **Timing:** decided after seeing the running time, **before any L1 score with dense history on
  test was available**. The stopped run wrote no output (results are written only on completion);
  its directory was renamed to `runs/h1v2-porto/e1/test-l1-aborted`. The dense-history L1 results
  on dev B (500 trips) had been seen before.

## Changes

1. **E1, L1 with dense history:** run on the **first 2,000 trips** of the seeded cost sample
   `data/h1v2/porto-cost-sample.csv` (a random permutation of the scorable trips of cohort all,
   used for the cost measurement). Id file: `data/h1v2/porto-e1-l1sub2000.csv`
   (trip_id, rank = order). Configuration, dense history, levels and all other settings as in
   amendment 04.
   - The comparison with equally sparse L1 and the between-method comparisons involving L1 are
     computed **paired on exactly these 2,000 trips** (cohort all; cohort long is the intersection
     with ge5). The other methods are still reported on the full set as already run.
2. **E5:**
   - T-SP, FP-M, HTMM, ST-M run on all 2,000 E5 sample trips as in amendment 04.
   - **L1 runs on the first 500 trips** of `data/h1v2/porto-e5-sample.csv` (id file
     `data/h1v2/porto-e5-l1sub500.csv`). All masks of those trips (4 types × 3 levels × 3 reps),
     same mask file.
   - The comparisons involving L1 are computed paired on these 500 trips.
3. Unchanged: primary contrast, thresholds, cohorts, reference, metrics, configurations, history,
   masks, bootstrap.

## Reporting

State clearly in the paper and the report: L1 with dense history was run only on a subsample
because of computational cost; the subsample is taken from a pre-defined seeded sample; the
decision was made after seeing the running time and before any dense-history L1 score on test
was available.
