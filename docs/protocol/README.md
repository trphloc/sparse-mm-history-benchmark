# Analysis protocol and amendments (Porto)

The analysis plan was locked before the large runs; later amendments added methods, experiments
and analyses, each written before the runs it governs (paper, Table "Protocol and amendments in
order"). The files below are English translations of the original documents, which cover both datasets
of the paper.

- Parts on the non-public Domain A, the dates of writing and internal references were removed.
  Where a removed passage carried meaning, the text says `[Domain A part removed]`. Rules,
  numbers and hashes are unchanged; wording and layout were adapted.
- The `prereg_sha256` field in the run manifests of the results bundle is the sha256 of the
  original protocol document, not of this translation, which therefore cannot be checked against
  it.
- "H1" is an earlier round of the study on the same data; trips whose H1 results had been seen
  are excluded (`data/porto/excluded-seen.csv`). Remarks such as "not committed" describe the
  project's notes at the time; the trip lists are published here.
- File paths are those of the original pipeline. `checksums/derived.sha256` maps the original
  trip lists (with the sha256 quoted in the documents) to the published files in `data/porto/`.
- Experiment E5 in these documents and in the code is E2 in the paper. "E2" in these documents
  means something else: in amendment 04, a planned independent-labeling check that was not done;
  in amendments 06–07a and `scripts/e2_blind.py`, the blind manual route labels. Method code names map to
  the paper as in `docs/methods.md`.

| File | Step in the paper's table | Content |
|---|---|---|
| `00-protocol.md` | 1 | protocol: 11 methods, cohorts, intervals, primary contrast, decision rule |
| `01-amendment-01.md`, `02-amendment-02.md` | 2 | ST-M and FMM |
| `03-amendment-03.md` | 3 | HTMM |
| `04-amendment-04.md`, `05-amendment-04a.md` | 4 | E1, E2, analyses by interval, route feature and error type; HMM-Select subsamples with dense history |
| `06-amendment-05.md` | 5 | order-aware metric F_o |
| `07-amendment-06.md`, `08-amendment-07.md`, `09-amendment-07a.md` | 6 | scoring against the manual route labels |
