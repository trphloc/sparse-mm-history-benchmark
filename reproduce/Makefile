# Porto pipeline of the paper, one target per step. Run from the repository root:
#
#   make -f reproduce/Makefile tables          # Level A: tables from the per-trip release bundle
#   make -f reproduce/Makefile data graph      # download Porto + OSM 2014, build the road graph
#   make -f reproduce/Makefile run-main ...    # Level C: rerun the experiments
#
# Every run target writes <RUNS>/<step>/manifest.json last and is skipped when that file
# exists, so an extracted release bundle (RUNS=runs/h1v2-porto) is never overwritten. To rerun
# and compare with the bundle, set another RUNS, e.g. RUNS=runs/rerun, then
#   uv run python scripts/compare_runs.py runs/h1v2-porto/confirm/tn12 runs/rerun/confirm/tn12
#
# Reading the test month requires HMM_HIST_CONFIRM=1 (set below for the test targets only).
# ST-M and FMM run in the Docker image built by `make docker`.

SHELL := /bin/bash
.SHELLFLAGS := -euo pipefail -c
PY ?= uv run python
# W: worker processes (results do not depend on it)
W ?= 8
RUNS ?= runs/h1v2-porto
IMAGE ?= hmm-hist-fmm
LEVELS := 30,60,120,180,240,300
# FMM_LEVELS: intervals covered by the 2 km UBODT
FMM_LEVELS := 30,60

D := data/porto
H := data/h1v2
P := data/pgt
TRIPS := $(D)/trips.parquet
GRAPH := $(D)/porto_drive.pkl
HIST := $(P)/porto-trips-x800-hist-2014-01_2014-04-s0-dt{v}.parquet
HIST_FILES := $(foreach v,30 60 120 180 240 300,$(P)/porto-trips-x800-hist-2014-01_2014-04-s0-dt$(v).ttime.json)
DENSE := $(P)/porto-trips-x800-hist-2014-01_2014-04-s0-dense.parquet
DEV := $(P)/porto-trips-x800-dev-2014-05-s2000.parquet
PGT := $(P)/porto-x800-test-h1v2-union15k.parquet
MAN_ALL := $(H)/porto-test-manifest-all.csv
MAN_GE5 := $(H)/porto-test-manifest-ge5.csv
UNION := $(D)/test-union-15k.csv
E2_MASKS := $(H)/porto-e5-masks.parquet
BLIND_MASKS := $(H)/porto-e2-blind300-masks.parquet
LABELS := $(D)/blind-labels
PICK := python3 reproduce/pick_configs.py

# keep intermediate files of chained rules (history parquet before its .ttime files)
.SECONDARY:

export HMM_DATASET := porto
TEST := HMM_HIST_CONFIRM=1
DOCKER = docker run --rm --user "$$(id -u):$$(id -g)" -e HOME=/tmp -e HMM_DATASET=porto \
	-e HMM_HIST_CONFIRM=1 -v "$$PWD":/work $(IMAGE) python
RUN := scripts/run_real.py --graph $(GRAPH) --trips $(TRIPS) --dmax 6000
RUN_TEST := $(RUN) --test --dev $(PGT) --part all --dev-n 0

.PHONY: help data graph check-inputs manifest pgt history docker fmm-network \
	run-main run-e1 run-e2 run-order run-blind score-blind tables all-runs

help:
	@grep -E '^## ' reproduce/Makefile | sed 's/^## //'

## data          download UCI 339 and OSM Portugal 2014-01-01, cut Porto, convert trips (about 20 min)
data: $(TRIPS) $(D)/porto.osm
$(D)/porto.osm $(D)/train.csv.zip &:
	bash scripts/fetch_porto.sh
$(TRIPS): $(D)/train.csv.zip
	$(PY) scripts/convert_porto.py $(D)/train.csv.zip $@

## graph         build the road graph (EPSG:32629; 181,486 nodes, 347,442 directed edges)
graph: $(GRAPH)
$(GRAPH): $(D)/porto.osm
	$(PY) scripts/build_graph.py $< $@

## check-inputs  downloaded files must match checksums/inputs.sha256; the graph and trip table are
##               compared by hash (may differ with library versions) and by counts (must match)
check-inputs:
	grep -E '^[0-9a-f]{64} .*\.(zip|pbf|osm)$$' checksums/inputs.sha256 | sha256sum -c -
	grep -E '^[0-9a-f]{64} .*\.(pkl|parquet)$$' checksums/inputs.sha256 | sha256sum -c - || \
	  echo "graph or trip table hash differs (library versions?); the counts below must still match"
	$(PY) reproduce/check_counts.py

## manifest      test-month cohorts (seeded order); checks the sha256 recorded in checksums/derived.sha256
manifest: $(MAN_ALL) $(MAN_GE5)
	@for f in $(MAN_ALL) $(MAN_GE5); do \
	  want=$$(grep " $$f " checksums/derived.sha256 | cut -c1-64); got=$$(sha256sum $$f | cut -c1-64); \
	  [ "$$want" = "$$got" ] && echo "$$f: sha256 matches" || { echo "$$f: sha256 differs"; exit 1; }; done
$(MAN_ALL): $(TRIPS)
	$(TEST) $(PY) scripts/h1v2_manifest.py --trips $(TRIPS) --start 2014-06-01 --end 2014-07-01 \
	  --exclude $(D)/excluded-seen.csv --min-points 5 --out $(H)/porto-test-manifest-all
$(MAN_GE5): $(TRIPS)
	$(TEST) $(PY) scripts/h1v2_manifest.py --trips $(TRIPS) --start 2014-06-01 --end 2014-07-01 \
	  --exclude $(D)/excluded-seen.csv --min-points 5 --min-kept 5 --out $(H)/porto-test-manifest-ge5

## pgt           dense-GPS references: test cohorts (union of both, 26,660 trips) and development month
pgt: $(PGT) $(DEV)
$(PGT): $(GRAPH) $(TRIPS)
	$(TEST) $(PY) scripts/build_pseudo_gt.py --graph $(GRAPH) --trips $(TRIPS) --start 2014-06-01 \
	  --end 2014-07-01 --ids-from $(UNION) --route-extra 800 --workers $(W) --out $@
$(DEV): $(GRAPH) $(TRIPS)
	$(PY) scripts/build_pseudo_gt.py --graph $(GRAPH) --trips $(TRIPS) --start 2014-05-01 \
	  --end 2014-06-01 --sample 2000 --seed 0 --min-points 5 --dt 0 --route-extra 800 --workers $(W) --out $@

## history       history months 2014-01..04: thinned at the six intervals and dense (E1), plus HTMM edge times
history: $(HIST_FILES) $(DENSE:.parquet=.ttime.json)
$(P)/porto-trips-x800-hist-2014-01_2014-04-s0-dt%.parquet: $(GRAPH) $(TRIPS)
	$(PY) scripts/build_pseudo_gt.py --graph $(GRAPH) --trips $(TRIPS) --start 2014-01-01 --end 2014-05-01 \
	  --sample 0 --seed 0 --min-points 5 --dt $* --route-extra 800 --workers $(W) --out $@
$(DENSE): $(GRAPH) $(TRIPS)
	$(PY) scripts/build_pseudo_gt.py --graph $(GRAPH) --trips $(TRIPS) --start 2014-01-01 --end 2014-05-01 \
	  --sample 0 --seed 0 --min-points 5 --dt 0 --route-extra 800 --workers $(W) --out $@
$(P)/%.ttime.json: $(P)/%.parquet
	$(PY) scripts/build_history_times.py --hist $< --workers $(W)

## docker        build the image with the fmm C++ library (ST-M, FMM)
docker:
	docker build -t $(IMAGE) -f docker/fmm/Dockerfile .

## fmm-network   FMM network and 2 km UBODT (about 7.3 GB on disk)
fmm-network: data/fmm/porto/ubodt_2000.bin
data/fmm/porto/ubodt_2000.bin: $(GRAPH)
	$(DOCKER) scripts/fmm_network.py --graph $(GRAPH) --delta 2000

# ---- main condition: 11 HMM / EFM / FP-M presets, ST-M, FMM, HTMM on the test cohorts --------------
## run-main      main condition, six intervals (about 17 h at 48 workers)
run-main: $(RUNS)/confirm/tn12/manifest.json $(RUNS)/confirm/stm/manifest.json \
	$(RUNS)/confirm/fmm/manifest.json $(RUNS)/confirm/htmm/manifest.json
$(RUNS)/confirm/tn12/manifest.json: | $(PGT) $(HIST_FILES)
	$(TEST) $(PY) $(RUN_TEST) --ids-from $(UNION) --configs configs/porto/hmm.json --dt $(LEVELS) \
	  --hist-pattern "$(HIST)" --workers $(W) --out $(@D)
$(RUNS)/confirm/stm/manifest.json: | $(PGT) $(HIST_FILES)
	$(PICK) $(RUNS)/stm-configs.json stm:ST-M
	$(DOCKER) $(RUN_TEST) --ids-from $(UNION) --configs $(RUNS)/stm-configs.json --dt $(LEVELS) \
	  --hist-pattern "$(HIST)" --workers $(W) --out $(@D)
$(RUNS)/confirm/fmm/manifest.json: | $(PGT) $(HIST_FILES) data/fmm/porto/ubodt_2000.bin
	$(PICK) $(RUNS)/fmm-configs.json fmm:FMM
	$(DOCKER) $(RUN_TEST) --ids-from $(UNION) --configs $(RUNS)/fmm-configs.json --dt $(FMM_LEVELS) \
	  --hist-pattern "$(HIST)" --workers $(W) --out $(@D)
$(RUNS)/confirm/htmm/manifest.json: | $(PGT) $(HIST_FILES)
	$(PICK) $(RUNS)/htmm-configs.json htmm:HTMM
	$(TEST) $(PY) $(RUN_TEST) --ids-from $(UNION) --configs $(RUNS)/htmm-configs.json --dt $(LEVELS) \
	  --hist-pattern "$(HIST)" --workers $(W) --out $(@D)

# ---- E1: fixed dense history ----------------------------------------------------------------------
## run-e1        E1, dense history: development check, FP-M/EFM and HTMM on the cohorts, HMM-Select on 2,000 trips
run-e1: $(foreach r,devB devB-htmm test-fp test-htmm test-l1sub,$(RUNS)/e1/$(r)/manifest.json)
$(RUNS)/e1/devB/manifest.json: | $(DEV) $(DENSE:.parquet=.ttime.json)
	$(PICK) $(RUNS)/e1/e1-configs.json hmm:L1,FP-M,EFM-OLD
	$(PY) $(RUN) --dev $(DEV) --part B --dev-n 500 --configs $(RUNS)/e1/e1-configs.json --dt $(LEVELS) \
	  --hist $(DENSE) --workers $(W) --out $(@D)
$(RUNS)/e1/devB-htmm/manifest.json: | $(DEV) $(DENSE:.parquet=.ttime.json)
	$(PICK) $(RUNS)/e1/e1-htmm-configs.json htmm:HTMM
	$(PY) $(RUN) --dev $(DEV) --part B --dev-n 500 --configs $(RUNS)/e1/e1-htmm-configs.json --dt $(LEVELS) \
	  --hist $(DENSE) --workers $(W) --out $(@D)
$(RUNS)/e1/test-fp/manifest.json: | $(PGT) $(DENSE:.parquet=.ttime.json)
	$(PICK) $(RUNS)/e1/e1-fp-configs.json hmm:FP-M,EFM-OLD
	$(TEST) $(PY) $(RUN_TEST) --ids-from $(UNION) --configs $(RUNS)/e1/e1-fp-configs.json --dt $(LEVELS) \
	  --hist $(DENSE) --workers $(W) --out $(@D)
$(RUNS)/e1/test-htmm/manifest.json: | $(PGT) $(DENSE:.parquet=.ttime.json)
	$(PICK) $(RUNS)/e1/e1-htmm-configs.json htmm:HTMM
	$(TEST) $(PY) $(RUN_TEST) --ids-from $(UNION) --configs $(RUNS)/e1/e1-htmm-configs.json --dt $(LEVELS) \
	  --hist $(DENSE) --workers $(W) --out $(@D)
$(RUNS)/e1/test-l1sub/manifest.json: | $(PGT) $(DENSE:.parquet=.ttime.json)
	$(PICK) $(RUNS)/e1/e1-l1-configs.json hmm:L1
	$(TEST) $(PY) $(RUN_TEST) --ids-from $(D)/e1-sub2000.csv --top 2000 --configs $(RUNS)/e1/e1-l1-configs.json \
	  --dt $(LEVELS) --hist $(DENSE) --workers $(W) --out $(@D)

# ---- E2: equal density masks (E5 in file names) ---------------------------------------------------
## run-e2        E2 masks on 2,000 long trips (HMM-Select on 500), dense history
run-e2: $(foreach r,dev dev-htmm dev-stm test-fast test-htmm test-l1sub test-stm,$(RUNS)/e5/$(r)/manifest.json)
$(RUNS)/e5/dev-masks.parquet: | $(DEV)
	mkdir -p $(@D)
	$(PY) scripts/e2_masks.py --pgt $(DEV) --trips $(TRIPS) --part B --n 50 --out $@
# The two mask files below are also in the results bundle: with the bundle extracted they are not
# rebuilt. To rebuild them as well, move data/h1v2/ aside before the rerun.
$(E2_MASKS): | $(PGT) $(MAN_GE5)
	$(TEST) $(PY) scripts/e2_masks.py --pgt $(PGT) --trips $(TRIPS) --manifest $(MAN_GE5) --top 15000 \
	  --n 2000 --sample-out $(H)/porto-e5-sample.csv --out $@
	cmp $(H)/porto-e5-sample.csv $(D)/e2-sample.csv
E2_DEV = --dev $(DEV) --part B --dev-n 0 --masks $(RUNS)/e5/dev-masks.parquet --hist $(DENSE) --workers $(W)
E2_TEST = --masks $(E2_MASKS) --hist $(DENSE) --workers $(W)
$(RUNS)/e5/dev/manifest.json: | $(RUNS)/e5/dev-masks.parquet $(DENSE:.parquet=.ttime.json)
	$(PICK) $(RUNS)/e5/e5-configs.json hmm:T-SP,L1,FP-M
	$(PY) $(RUN) --configs $(RUNS)/e5/e5-configs.json $(E2_DEV) --out $(@D)
$(RUNS)/e5/dev-htmm/manifest.json: | $(RUNS)/e5/dev-masks.parquet $(DENSE:.parquet=.ttime.json)
	$(PICK) $(RUNS)/e5/e5-htmm-configs.json htmm:HTMM
	$(PY) $(RUN) --configs $(RUNS)/e5/e5-htmm-configs.json $(E2_DEV) --out $(@D)
$(RUNS)/e5/dev-stm/manifest.json: | $(RUNS)/e5/dev-masks.parquet $(DENSE:.parquet=.ttime.json)
	$(PICK) $(RUNS)/e5/e5-stm-configs.json stm:ST-M
	$(DOCKER) $(RUN) --configs $(RUNS)/e5/e5-stm-configs.json $(E2_DEV) --out $(@D)
$(RUNS)/e5/test-fast/manifest.json: | $(E2_MASKS) $(DENSE:.parquet=.ttime.json)
	$(PICK) $(RUNS)/e5/e5-fast-configs.json hmm:T-SP,FP-M
	$(TEST) $(PY) $(RUN_TEST) --configs $(RUNS)/e5/e5-fast-configs.json $(E2_TEST) --out $(@D)
$(RUNS)/e5/test-htmm/manifest.json: | $(E2_MASKS) $(DENSE:.parquet=.ttime.json)
	$(PICK) $(RUNS)/e5/e5-htmm-configs.json htmm:HTMM
	$(TEST) $(PY) $(RUN_TEST) --configs $(RUNS)/e5/e5-htmm-configs.json $(E2_TEST) --out $(@D)
$(RUNS)/e5/test-l1sub/manifest.json: | $(E2_MASKS) $(DENSE:.parquet=.ttime.json)
	$(PICK) $(RUNS)/e5/e5-l1-configs.json hmm:L1
	$(TEST) $(PY) $(RUN_TEST) --configs $(RUNS)/e5/e5-l1-configs.json --ids-from $(D)/e2-sub500.csv --top 500 \
	  $(E2_TEST) --out $(@D)
$(RUNS)/e5/test-stm/manifest.json: | $(E2_MASKS) $(DENSE:.parquet=.ttime.json)
	$(PICK) $(RUNS)/e5/e5-stm-configs.json stm:ST-M
	$(DOCKER) $(RUN_TEST) --configs $(RUNS)/e5/e5-stm-configs.json $(E2_TEST) --out $(@D)

# ---- F_o: order-aware score on 1,000 trips (threats to validity) ----------------------------------
## run-order     saved routes for the order-aware score F_o (1,000 trips)
run-order: $(RUNS)/amend05/main/manifest.json $(RUNS)/amend05/stm/manifest.json
ORDER = --ids-from $(D)/order-sub1000.csv --dt $(LEVELS) --hist-pattern "$(HIST)" --save-routes --workers $(W)
$(RUNS)/amend05/main/manifest.json: | $(PGT) $(HIST_FILES)
	$(PICK) $(RUNS)/amend05/main-configs.json hmm:T-SP,L1,FP-M htmm:HTMM
	$(TEST) HMM_WORKER_RECYCLE=1 $(PY) $(RUN_TEST) --configs $(RUNS)/amend05/main-configs.json $(ORDER) --out $(@D)
$(RUNS)/amend05/stm/manifest.json: | $(PGT) $(HIST_FILES)
	$(PICK) $(RUNS)/amend05/stm-configs.json stm:ST-M
	$(DOCKER) $(RUN_TEST) --configs $(RUNS)/amend05/stm-configs.json $(ORDER) --out $(@D)

# ---- manual route labels: saved routes on the 300 blind-labeled trips ------------------------------
## run-blind     saved routes on the 300 labeled trips: main condition, E2 masks, dense history, other methods
run-blind: $(foreach r,amend06/main amend06/stm amend06/mask-main amend06/mask-stm amend07/dense \
	amend07/efm-sparse amend07a/rest amend07a/fmm,$(RUNS)/$(r)/manifest.json)
BLIND = --ids-from $(D)/blind300.csv --save-routes --workers $(W)
$(H)/porto-e2-blind300.csv: $(LABELS)/sample.json
	$(PY) scripts/e2_blind.py ids --labels $(LABELS) --n 300 --out $@
	cmp $@ $(D)/blind300.csv
$(BLIND_MASKS): | $(PGT) $(MAN_GE5) $(E2_MASKS)
	$(TEST) $(PY) scripts/e2_blind.py masks --pgt $(PGT) --trips $(TRIPS) --ids $(D)/blind300.csv \
	  --manifest $(MAN_GE5) --check-against $(E2_MASKS) --out $@
$(RUNS)/amend06/main/manifest.json: | $(PGT) $(HIST_FILES) $(H)/porto-e2-blind300.csv
	$(PICK) $(RUNS)/amend06/main-configs.json hmm:T-SP,L1,FP-M htmm:HTMM
	$(TEST) HMM_WORKER_RECYCLE=1 $(PY) $(RUN_TEST) --configs $(RUNS)/amend06/main-configs.json $(BLIND) \
	  --dt $(LEVELS) --hist-pattern "$(HIST)" --out $(@D)
$(RUNS)/amend06/stm/manifest.json: | $(PGT) $(HIST_FILES) $(H)/porto-e2-blind300.csv
	$(PICK) $(RUNS)/amend06/stm-configs.json stm:ST-M
	$(DOCKER) $(RUN_TEST) --configs $(RUNS)/amend06/stm-configs.json $(BLIND) --dt $(LEVELS) \
	  --hist-pattern "$(HIST)" --out $(@D)
$(RUNS)/amend06/mask-main/manifest.json: | $(BLIND_MASKS) $(DENSE:.parquet=.ttime.json)
	$(PICK) $(RUNS)/amend06/mask-configs.json hmm:T-SP,L1,FP-M htmm:HTMM
	$(TEST) HMM_WORKER_RECYCLE=1 $(PY) $(RUN_TEST) --configs $(RUNS)/amend06/mask-configs.json \
	  --masks $(BLIND_MASKS) --hist $(DENSE) --save-routes --workers $(W) --out $(@D)
$(RUNS)/amend06/mask-stm/manifest.json: | $(BLIND_MASKS) $(DENSE:.parquet=.ttime.json)
	$(PICK) $(RUNS)/amend06/mask-stm-configs.json stm:ST-M
	$(DOCKER) $(RUN_TEST) --configs $(RUNS)/amend06/mask-stm-configs.json --masks $(BLIND_MASKS) \
	  --hist $(DENSE) --save-routes --workers $(W) --out $(@D)
$(RUNS)/amend07/dense/manifest.json: | $(PGT) $(DENSE:.parquet=.ttime.json)
	$(PICK) $(RUNS)/amend07/dense-configs.json hmm:FP-M,EFM-OLD,L1 htmm:HTMM
	$(TEST) HMM_WORKER_RECYCLE=1 $(PY) $(RUN_TEST) --configs $(RUNS)/amend07/dense-configs.json $(BLIND) \
	  --dt $(LEVELS) --hist $(DENSE) --out $(@D)
$(RUNS)/amend07/efm-sparse/manifest.json: | $(PGT) $(HIST_FILES)
	$(PICK) $(RUNS)/amend07/efm-sparse-configs.json hmm:EFM-OLD
	$(TEST) HMM_WORKER_RECYCLE=1 $(PY) $(RUN_TEST) --configs $(RUNS)/amend07/efm-sparse-configs.json $(BLIND) \
	  --dt $(LEVELS) --hist-pattern "$(HIST)" --out $(@D)
$(RUNS)/amend07a/rest/manifest.json: | $(PGT) $(HIST_FILES)
	$(PICK) $(RUNS)/amend07a/rest-configs.json hmm:T-K,L0,L2,L2tau,L3,Lalt,GREEDY-SP,EFM-OLD
	$(TEST) HMM_WORKER_RECYCLE=1 $(PY) $(RUN_TEST) --configs $(RUNS)/amend07a/rest-configs.json $(BLIND) \
	  --dt $(LEVELS) --hist-pattern "$(HIST)" --out $(@D)
$(RUNS)/amend07a/fmm/manifest.json: | $(PGT) $(HIST_FILES) data/fmm/porto/ubodt_2000.bin
	$(PICK) $(RUNS)/amend07a/fmm-configs.json fmm:FMM
	$(DOCKER) $(RUN_TEST) --configs $(RUNS)/amend07a/fmm-configs.json $(BLIND) --dt $(FMM_LEVELS) \
	  --hist-pattern "$(HIST)" --out $(@D)

## score-blind   score the saved routes of RUNS against the 300 labels (needs the graph, about 3 min)
##               and compare with the scores in the bundle. For a rerun (RUNS other than the bundle)
##               the scores go to RUNS/amend06/score/... where `make tables` reads them; for the
##               bundle itself they go to RESCORE, so the stored scores are not overwritten.
BUNDLE ?= runs/h1v2-porto
RESCORE ?= runs/rescore
SC = $(if $(filter $(abspath $(BUNDLE)),$(abspath $(RUNS))),$(RESCORE),$(RUNS))
LAB = --labels $(LABELS) --ids $(D)/blind300.csv --graph $(GRAPH)
score-blind: | $(GRAPH)
	$(PY) scripts/e2_blind.py score --kind main $(LAB) \
	  --new $(RUNS)/amend06/main/trips.parquet,$(RUNS)/amend06/stm/trips.parquet \
	  --old $(RUNS)/confirm/tn12/trips.parquet,$(RUNS)/confirm/stm/trips.parquet,$(RUNS)/confirm/htmm/trips.parquet \
	  --ge5 $(D)/cohort-ge5.csv --out $(SC)/amend06/score/main
	$(PY) scripts/e2_blind.py score --kind mask $(LAB) \
	  --new $(RUNS)/amend06/mask-main/trips.parquet,$(RUNS)/amend06/mask-stm/trips.parquet \
	  --old $(RUNS)/e5/test-fast/trips.parquet,$(RUNS)/e5/test-l1sub/trips.parquet,$(RUNS)/e5/test-htmm/trips.parquet,$(RUNS)/e5/test-stm/trips.parquet \
	  --l1-ids $(D)/e2-sub500.csv --out $(SC)/amend06/score/mask
	$(PY) scripts/e1_blind.py score $(LAB) --dense $(RUNS)/amend07/dense/trips.parquet \
	  --efm-sparse $(RUNS)/amend07/efm-sparse/trips.parquet --a06 $(RUNS)/amend06 --e1 $(RUNS)/e1 \
	  --confirm $(RUNS)/confirm --l1-ids $(D)/e1-sub2000.csv --out $(SC)/amend07/score/e1
	$(PY) scripts/rest_blind.py score $(LAB) --new $(RUNS)/amend07a/rest/trips.parquet \
	  --fmm $(RUNS)/amend07a/fmm/trips.parquet --a06 $(RUNS)/amend06 --confirm $(RUNS)/confirm \
	  --out $(SC)/amend07a/score/rest
	@if [ -d $(BUNDLE)/amend06/score ]; then $(PY) reproduce/compare_scores.py $(SC) $(BUNDLE); \
	  else echo "no bundle at $(BUNDLE): scores written to $(SC), not compared"; fi

## all-runs      every run target (Level C, about 37 h wall at 48 workers, up to 90 GB RAM)
all-runs: run-main run-e1 run-e2 run-order run-blind

## tables        Level A: every Porto table and in-text number from the per-trip outputs in RUNS,
##               written to reproduce/out/ and checked against the numbers in reproduce/expected/
##               (about 10 min, 3 GB RAM). For a rerun, run score-blind with the same RUNS first.
TABLES := configs_table main_tables connect e1_e2 order coverage mechanisms human
tables:
	@test -d $(RUNS)/confirm/tn12 || { echo "$(RUNS) not found: extract porto-results-v1.tar.gz at the repository root, or set RUNS"; exit 1; }
	@test -f $(RUNS)/amend06/score/main-trip-scores.parquet || { echo "$(RUNS)/amend06/score/ missing: run make score-blind RUNS=$(RUNS) first"; exit 1; }
	@for s in $(TABLES); do echo "== reproduce/$$s.py"; PORTO_RUNS=$(RUNS) $(PY) reproduce/$$s.py || exit 1; done
