"""Write a run configuration file with selected methods from the locked configurations.

    python reproduce/pick_configs.py OUT hmm:T-SP,L1,FP-M htmm:HTMM

Each argument after OUT is <file in configs/porto without .json>:<comma-separated method keys>.
The values are copied unchanged, so a run reads exactly the locked settings of those methods.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    out, specs = Path(sys.argv[1]), sys.argv[2:]
    picked = {}
    for spec in specs:
        name, keys = spec.split(":")
        src = json.loads((ROOT / "configs" / "porto" / f"{name}.json").read_text())
        for k in keys.split(","):
            picked[k] = src[k]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(picked, indent=1))
    print(f"{out}: {', '.join(picked)}")


if __name__ == "__main__":
    main()
