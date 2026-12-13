"""Separately gated campaigns for the OpenAI API. No environment file loader."""

import http.client
import json
import os
import sys
import time
from pathlib import Path

import torch
from adaptation import CELLS, episode, remember
from scientist import read
from vision_train import SEEDS

from reasonforge.core import digest
from reasonforge.integration.provider import SNAPSHOTS, PaidChat, ProviderFailure
from reasonforge.memory import atomic, lock

HOST = "api.openai.com"


def plan(cfg, stage):
    if stage not in ("smoke", "comparison"):
        raise ValueError("stage")
    s = cfg[stage]
    if cfg["endpoint"] != "https://api.openai.com/v1/chat/completions" or cfg[
        "models"
    ] != list(SNAPSHOTS):
        raise PermissionError("unreviewed endpoint or price")
    if not 0 < s["cap_usd"] <= {"smoke": 5, "comparison": 15}[stage]:
        raise ValueError("ceiling")
    if not s["seeds"] or not s["cells"] or s["cells"][0] != "000":
        raise ValueError("baseline required")
    jobs = []
    for cell in s["cells"]:
        for role in ["single", "team", "memory"] if cell == "000" else ["single"]:
            for seed in s["seeds"]:
                if cell not in CELLS or seed not in SEEDS:
                    raise ValueError("task")
                jobs.append((role, cell, seed))
    if len(set(jobs)) != len(jobs):
        raise ValueError("duplicate")
    budgets = {
        m: 9 * len(jobs) * (4096 * i + o * t) for m, (i, o, t) in SNAPSHOTS.items()
    }
    if sum(budgets.values()) > s["cap_usd"] * 1_000_000:
        raise ValueError("stage budget")
    return jobs, budgets


def credential():
    return os.environ["OPENAI_API_KEY"]


def available(model):
    conn = http.client.HTTPSConnection(HOST, timeout=25)
    try:
        conn.request(
            "GET",
            "/v1/models/" + model,
            headers={"Authorization": "Bearer " + credential()},
        )
        response = conn.getresponse()
        if (
            response.status == 200
            and json.loads(response.read(32768)).get("id") == model
        ):
            return
    except (KeyError, OSError, ValueError, http.client.HTTPException, AttributeError):
        pass
    finally:
        conn.close()
    raise ProviderFailure("account preflight failed")


def main(stage):
    cfg = read("configs/adaptive_pilot.json")
    jobs, budgets = plan(cfg, stage)
    if cfg[stage]["approved"] is not True:
        raise PermissionError("stage requires explicit owner approval")
    settings = read("configs/local_science.json")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = Path("artifacts/paid_v7") / stage
    with lock(root):
        manifest = root / "plan.json"
        spec = {
            "digest": digest([stage, cfg[stage], jobs, budgets, settings]),
            "budgets": budgets,
        }
        if manifest.exists() and read(manifest) != spec:
            raise PermissionError("stage drift")
        atomic(manifest, spec)
        for model in budgets:
            available(model)
        for model, budget in budgets.items():
            history: dict = {}
            for role, cell, seed in jobs:
                name = f"{role}/{cell}/{seed}"
                path = root / model / name
                file = path / "record.json"
                previous = history.setdefault((role, cell), [])
                if file.exists():
                    row = read(file)
                else:
                    path.mkdir(parents=True)
                    approval = {
                        "approved_host": HOST,
                        "approved_usd": budget / 1e6,
                        "approved_model": model,
                        "enabled": True,
                    }
                    client = PaidChat(
                        approval,
                        root / model / "meter",
                        name,
                        settings["roles"],
                        credential,
                    )
                    row = episode(seed, cell, role, path, previous, client)
                    if time.monotonic() >= client.deadline:
                        raise TimeoutError("deadline")
                    atomic(file, row)
                previous.append(remember(row))


if __name__ == "__main__":
    main(sys.argv[1])
