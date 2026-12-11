"""Write the development A/B trip ids used for tuning and print their sha256.

Same rule as ``realdata.load_dev``: unbroken dev pseudo-GT trips sorted by id, even positions = A
(tuning), odd = B (reporting), first 500 of each. Output: data/dev-ids/<city>-dev-{A,B}.csv;
the published copies are data/porto/dev-{A,B}.csv (same bytes, see checksums/derived.sha256).

    uv run python scripts/dev_ids.py
"""

import hashlib
from pathlib import Path

from hmm_hist.realdata import load_dev

DEV = {
    "porto": ("data/pgt/porto-trips-x800-dev-2014-05-s2000.parquet", "data/porto/trips.parquet"),
}


def main() -> None:
    out = Path("data/dev-ids")
    out.mkdir(parents=True, exist_ok=True)
    for city, (dev, trips) in DEV.items():
        for part in "AB":
            ids = sorted(str(t.trip_id) for t in load_dev(dev, trips, part, 500))
            f = out / f"{city}-dev-{part}.csv"
            f.write_text("trip_id\n" + "\n".join(ids) + "\n")
            print(f"{f}: {len(ids)} trips, sha256 {hashlib.sha256(f.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
