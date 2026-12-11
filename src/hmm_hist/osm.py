"""Build a RoadGraph from an OSM XML file.

``legacy=True`` reproduces the edge rules of the old EFM code (process_street_map.py):
* only ways with a ``highway`` tag **and** a non-empty ``name``;
* every pair of consecutive way nodes is one edge; both directions unless ``oneway=yes``
  (``oneway=-1`` and roundabouts are not treated specially, as in the old code);
* coordinates projected from EPSG:4326 to the metric CRS ``crs`` of the dataset.

``legacy=False`` keeps drivable highway classes regardless of name and honours
``oneway=yes/true/1/-1`` and ``junction=roundabout``.

Edge external id = (osm_u, osm_v) as strings, i.e. the old ``"u_v"`` key.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from pyproj import Transformer

from .graph import RoadGraph

DRIVABLE = {
    "motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential",
    "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link",
    "living_street", "service", "road",
}  # fmt: skip


def load_osm(path: str | Path, legacy: bool = True, crs: str = "EPSG:32629") -> RoadGraph:
    node_ll: dict[str, tuple[float, float]] = {}
    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for _, el in ET.iterparse(str(path), events=("end",)):
        if el.tag == "node":
            node_ll[el.get("id")] = (float(el.get("lat")), float(el.get("lon")))
            el.clear()
        elif el.tag == "way":
            tags = {t.get("k"): t.get("v") for t in el.iter("tag")}
            refs = [n.get("ref") for n in el.iter("nd")]
            el.clear()
            hw = tags.get("highway")
            if hw is None:
                continue
            if legacy:
                if not tags.get("name"):
                    continue
                forward = tags.get("oneway") == "yes"
                reverse = False
            else:
                if hw not in DRIVABLE:
                    continue
                ow = tags.get("oneway")
                forward = ow in ("yes", "true", "1") or tags.get("junction") == "roundabout"
                reverse = ow == "-1"
            for a, b in zip(refs[:-1], refs[1:], strict=True):
                if a == b or a not in node_ll or b not in node_ll:
                    continue
                dirs = [(b, a)] if reverse else ([(a, b)] if forward else [(a, b), (b, a)])
                for p in dirs:
                    if p not in seen:  # first way wins for duplicated node pairs
                        seen.add(p)
                        pairs.append(p)
    used = sorted({n for p in pairs for n in p}, key=lambda s: int(s))
    index = {n: i for i, n in enumerate(used)}
    lat = np.array([node_ll[n][0] for n in used])
    lon = np.array([node_ll[n][1] for n in used])
    tr = Transformer.from_crs("EPSG:4326", crs)  # authority axis order: (lat, lon)
    x, y = tr.transform(lat, lon)
    return RoadGraph(
        node_xy=np.column_stack([x, y]),
        edge_u=np.array([index[a] for a, _ in pairs]),
        edge_v=np.array([index[b] for _, b in pairs]),
        edge_ext=pairs,
        node_ext=used,
        crs=crs,
    )
