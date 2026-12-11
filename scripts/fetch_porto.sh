#!/usr/bin/env bash
# Download the Porto data into data/porto/ and record provenance.
#
#   bash scripts/fetch_porto.sh
#
# 1. UCI 339 "Taxi Service Trajectory - Prediction Challenge, ECML PKDD 2015" (CC BY 4.0):
#    the dataset zip (~509 MB); train.csv.zip is extracted from it.
# 2. OpenStreetMap (ODbL): Geofabrik's archived Portugal extract of 2014-01-01, cut to the ways
#    with a highway tag inside the porto bbox (datasets.py) by scripts/extract_osm_pbf.py.
# Existing files are kept (delete them by hand to download again). data/porto/SOURCES.json
# records URL, UTC time, size and sha256 of every file. Nothing here is uploaded anywhere.
set -euo pipefail
cd "$(dirname "$0")/.."
D=data/porto
mkdir -p "$D"
UCI_URL=${UCI_URL:-https://archive.ics.uci.edu/static/public/339/taxi+service+trajectory+prediction+challenge+ecml+pkdd+2015.zip}
# Map snapshot of 2014-01-01, the first day of the history months.
PBF=${PBF:-portugal-140101.osm.pbf}
PBF_URL=${PBF_URL:-https://download.geofabrik.de/europe/$PBF}
UA="sparse-mm-history-benchmark/1.0 (academic map-matching research)"

record() {  # record <file> <url>
  uv run python - "$1" "$2" <<'PY'
import hashlib, json, sys, time
from pathlib import Path
f, url = Path(sys.argv[1]), sys.argv[2]
src = Path("data/porto/SOURCES.json")
meta = json.loads(src.read_text()) if src.exists() else {}
h = hashlib.sha256()
with open(f, "rb") as fh:
    for b in iter(lambda: fh.read(1 << 20), b""):
        h.update(b)
meta[f.name] = dict(url=url, recorded_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    bytes=f.stat().st_size, sha256=h.hexdigest())
src.write_text(json.dumps(meta, indent=1))
print(f.name, meta[f.name]["bytes"], meta[f.name]["sha256"][:16])
PY
}

if [ ! -s "$D/uci339.zip" ]; then
  echo "downloading UCI 339 ..."
  curl -fL --retry 3 -A "$UA" -o "$D/uci339.zip.tmp" "$UCI_URL"
  mv "$D/uci339.zip.tmp" "$D/uci339.zip"
  record "$D/uci339.zip" "$UCI_URL"
fi
if [ ! -s "$D/train.csv.zip" ]; then
  unzip -o -j "$D/uci339.zip" 'train.csv.zip' -d "$D"
  record "$D/train.csv.zip" "unzipped from uci339.zip"
fi

if [ ! -s "$D/porto.osm" ]; then
  if [ ! -s "$D/$PBF" ]; then
    echo "downloading OSM $PBF (Geofabrik) ..."
    curl -fL --retry 3 -A "$UA" -o "$D/$PBF.tmp" "$PBF_URL"
    mv "$D/$PBF.tmp" "$D/$PBF"
  fi
  # way[highway] with a node in the porto bbox (datasets.py); records both files in SOURCES.json
  HMM_DATASET=porto uv run --with osmium==4.4.0 python scripts/extract_osm_pbf.py "$D/$PBF" "$D/porto.osm" --url "$PBF_URL"
fi
cat "$D/SOURCES.json"
