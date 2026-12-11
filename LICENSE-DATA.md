# Data licence

The code in this repository is licensed under the Apache License 2.0 (`LICENSE`). The data are
licensed separately, as follows.

## What is covered

- `data/porto/`: the trip ID lists (`*.csv`) and the 300 manual route labels
  (`blind-labels/`);
- `configs/porto/`: the locked method configurations;
- the per-trip results bundle attached to the GitHub release (`runs/h1v2-porto/`,
  `data/h1v2/`).

These files are made available under the
[Open Database License (ODbL) 1.0](https://opendatacommons.org/licenses/odbl/1-0/). Any rights in
the individual contents of the database are licensed under the
[Database Contents License 1.0](https://opendatacommons.org/licenses/dbcl/1-0/).

## Why ODbL

The route labels and the per-trip results refer to edges of a road graph built from
OpenStreetMap, and the results contain routes on that graph. They are derived from OpenStreetMap,
so they are shared under the same licence as OpenStreetMap.

## Sources and attribution

- **Road network:** © OpenStreetMap contributors, available under the ODbL 1.0
  (<https://www.openstreetmap.org/copyright>). Portugal extract of 2014-01-01 by Geofabrik GmbH
  (<https://download.geofabrik.de/>).
- **Trips:** "Taxi Service Trajectory - Prediction Challenge, ECML PKDD 2015", UCI Machine Learning
  Repository, DOI 10.24432/C55W25, licensed under the
  [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
  licence. The trip ID lists contain only the dataset's public `TRIP_ID` values and derived counts
  and flags. They contain no coordinates; the GPS traces are downloaded from the original source
  by `scripts/fetch_porto.sh`.

When you use these data, please credit OpenStreetMap contributors and the Porto dataset as above,
and cite the paper (see `README.md`).
