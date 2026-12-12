import json
from pathlib import Path

from reasonforge.experiment import Config, run

cfg = Config.model_validate_json(Path("configs/pilot.json").read_text()).model_copy(
    update={"seeds": (11,), "id": "replicate_11"}
)
run(cfg)
for p in sorted(Path("artifacts/replicate_11").glob("D*/done.json")):
    old = json.loads((Path("artifacts/pilot_v1") / p.parent.name / p.name).read_text())
    new = json.loads(p.read_text())
    assert len(old["rows"]) == len(new["rows"])
    for a, b in zip(old["rows"], new["rows"]):
        for k in (
            "table",
            "iid",
            "independent",
            "reverse",
            "status",
            "S",
            "distance",
            "decision",
            "witnesses",
        ):
            assert a[k] == b[k], (k, a[k], b[k])
    print(
        p.parent,
        len(new["rows"]),
        "matched deployment, reason, witness counts, metrics, distance and decisions",
    )
