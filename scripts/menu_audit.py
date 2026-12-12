import json
from pathlib import Path

from local_science import acquire

from reasonforge.discovery.scientist import parse
from reasonforge.integration.local import LocalModel
from reasonforge.memory import atomic, lock


def main() -> None:
    cfg = json.loads(Path("configs/local_science.json").read_text())
    root = Path("artifacts/menu_v5")
    with lock(root):
        for policy in ("single", "team", "memory"):
            for seed in cfg["seeds"]:
                original = Path(f"artifacts/local_v5/{policy}/{seed}")
                out = root / policy / str(seed)
                if (out / "done.json").exists():
                    continue
                out.mkdir(parents=True)
                model = LocalModel(cfg, out, seed)
                acts: list[str] = []
                for k in (1, 2):
                    packet = json.loads(
                        json.loads((original / f"request_{k}.json").read_text())[
                            "prompt"
                        ]
                    )
                    packet["choices"].reverse()
                    if k == 2:
                        packet["evidence"]["search"] = acts[0]
                    try:
                        response = model.complete(
                            json.dumps(packet, sort_keys=True), max_tokens=96
                        )
                        acts.append(parse(response, packet["choices"]).action)
                    except (ValueError, RuntimeError, OSError) as exc:
                        atomic(out / "done.json", {"error": str(exc)})
                        break
                if len(acts) == 2:
                    examples = acquire(seed, acts[0], acts[1] == "filter")
                    atomic(
                        out / "done.json",
                        {
                            "seed": seed,
                            "actions": acts,
                            "hits": sum(e[3] for e in examples),
                            "examples": examples,
                        },
                    )
                    print(seed, policy, acts, flush=True)


if __name__ == "__main__":
    main()
