import json
import sys

import pytest

from reasonforge import cli, experiment


def test_cli_smoke_resume_and_tamper(tmp_path, monkeypatch):
    run = experiment.run
    monkeypatch.setattr(experiment, "run", lambda cfg: run(cfg, tmp_path))
    monkeypatch.setattr(
        sys, "argv", ["reasonforge", "run", "--config", "configs/smoke.json"]
    )
    cli.main()
    root = tmp_path / "smoke_v1"
    runs = list(root.glob("D*/done.json"))
    assert len(runs) == 4
    assert any(len(json.loads(p.read_text())["rows"]) == 7 for p in runs)
    before = {p: p.stat().st_mtime_ns for p in runs}
    cli.main()
    assert all(p.stat().st_mtime_ns == v for p, v in before.items())
    runs[0].with_name("I0.pt").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="artifact changed"):
        cli.main()
