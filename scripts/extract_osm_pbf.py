"""Cut the highway ways of a dataset's bounding box out of an OSM .pbf extract, as OSM XML.

Used by scripts/fetch_porto.sh. It keeps every way with a ``highway`` tag that has at least
one node inside the bbox of HMM_DATASET (datasets.py), with all nodes of those ways (also the
ones outside the bbox). Output order is nodes, then ways, both by id, which is what
``hmm_hist.osm.load_osm`` reads. Provenance of the .pbf and of the cut goes to SOURCES.json
next to the output.

    HMM_DATASET=porto uv run --with osmium python scripts/extract_osm_pbf.py \
        data/porto/portugal-140101.osm.pbf data/porto/porto.osm \
        --url https://download.geofabrik.de/europe/portugal-140101.osm.pbf

pyosmium is not a project dependency (only this step needs it), hence ``--with osmium``.
"""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from xml.sax.saxutils import quoteattr

import osmium

from hmm_hist.datasets import get as get_dataset


class HighwayCut(osmium.SimpleHandler):
    def __init__(self, bbox: tuple[float, float, float, float]):
        super().__init__()
        self.w, self.s, self.e, self.n = bbox
        self.nodes: dict[int, tuple[float, float]] = {}
        self.ways: dict[int, tuple[list[int], list[tuple[str, str]]]] = {}
        self.skipped = 0  # highway ways in the bbox with a node whose location is missing

    def way(self, w):
        if "highway" not in w.tags:
            return
        locs = [(n.ref, n.location) for n in w.nodes]
        if not all(loc.valid() for _, loc in locs):
            self.skipped += 1
            return
        if not any(self.w <= loc.lon <= self.e and self.s <= loc.lat <= self.n for _, loc in locs):
            return
        for ref, loc in locs:
            self.nodes[ref] = (loc.lat, loc.lon)
        self.ways[w.id] = ([r for r, _ in locs], [(t.k, t.v) for t in w.tags])


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def record(src: Path, f: Path, url: str, **extra) -> None:
    meta = json.loads(src.read_text()) if src.exists() else {}
    meta[f.name] = dict(
        url=url,
        recorded_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        bytes=f.stat().st_size,
        sha256=sha256(f),
        **extra,
    )
    src.write_text(json.dumps(meta, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pbf")
    ap.add_argument("out")
    ap.add_argument("--url", required=True, help="where the .pbf was downloaded from")
    a = ap.parse_args()
    pbf, out = Path(a.pbf), Path(a.out)
    bbox = get_dataset().bbox
    if bbox is None:
        raise SystemExit("dataset has no bbox")
    h = HighwayCut(bbox)
    h.apply_file(str(pbf), locations=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        f.write('<osm version="0.6" generator="extract_osm_pbf.py">\n')
        for i in sorted(h.nodes):
            lat, lon = h.nodes[i]
            f.write(f' <node id="{i}" lat="{lat:.7f}" lon="{lon:.7f}"/>\n')
        for i in sorted(h.ways):
            refs, tags = h.ways[i]
            f.write(f' <way id="{i}">\n')
            f.writelines(f'  <nd ref="{r}"/>\n' for r in refs)
            f.writelines(f"  <tag k={quoteattr(k)} v={quoteattr(v)}/>\n" for k, v in tags)
            f.write(" </way>\n")
        f.write("</osm>\n")
    os.replace(tmp, out)  # file appears only when complete
    reader = osmium.io.Reader(str(pbf))
    stamp = reader.header().get("osmosis_replication_timestamp", "")
    reader.close()
    src = out.parent / "SOURCES.json"
    record(src, pbf, a.url, osm_snapshot=stamp)
    record(
        src,
        out,
        f"cut from {pbf.name} by scripts/extract_osm_pbf.py",
        bbox_w_s_e_n=list(bbox),
        rule="way[highway] with a node in bbox, plus all their nodes",
        osm_snapshot=stamp,
        ways=len(h.ways),
        nodes=len(h.nodes),
        ways_skipped_missing_node=h.skipped,
    )
    print(f"ways={len(h.ways)} nodes={len(h.nodes)} skipped={h.skipped} snapshot={stamp}")


if __name__ == "__main__":
    main()
