"""Check historical pins and deterministic outputs excluding clock measurements."""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

store = Path("artifacts/learning")
counts: Counter = Counter()
for name in ("historical", "papers", "tables/checkpoints"):
    for line in Path("learning/" + name + ".sha256").read_text().splitlines():
        h, p = line.split(maxsplit=1)
        src = Path(p)
        assert hashlib.sha256(src.read_bytes()).hexdigest() == h, p
        counts[name] += 1
        if name == "tables/checkpoints" and len(sys.argv) == 2:
            new = Path(sys.argv[1]) / src.relative_to(store / "pilot1")
            if src.name == "fit.json":
                assert json.loads(src.read_text())[0] == json.loads(new.read_text())[0]
            else:
                assert new.read_bytes() == src.read_bytes(), src
            counts["replayed"] += 1
print(counts)
