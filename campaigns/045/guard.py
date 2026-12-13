"""Single-writer prepaid transaction supervisor. Run from repository root."""

import fcntl
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import psutil

P = Path("proposals/045")
for entry in (P / "SHA256SUMS").read_text().splitlines():
    h, n = entry.split()
    assert hashlib.sha256((P / n).read_bytes()).hexdigest() == h
L = json.loads((P / "limits.json").read_text())
D = Path("artifacts/045").resolve()
J = D / "ledger.jsonl"
lock = (D / "lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


def log(**data):
    with J.open("a") as f:
        print(json.dumps(dict(at=time.time(), **data)), file=f, flush=True)
        os.fsync(f.fileno())


def cpu():
    t = resource.getrusage(resource.RUSAGE_CHILDREN)
    return t.ru_utime + t.ru_stime


def size():
    return sum(p.stat().st_size for p in D.rglob("*") if p.is_file())


def execute(job):
    rows = [json.loads(t) for t in J.read_text().splitlines()] if J.exists() else []
    if rows:
        assert rows[-1]["event"] == "end"
    assert not any(r["job"] == job for r in rows)
    kind = job.split("-")[0]
    phase, q, checks, fits, mb = {
        "archive": ("historical_and_fixtures", 700000, 800000, 0, 64),
        "audit": ("historical_and_fixtures", 0, 400000, 0, 64),
        "test": ("historical_and_fixtures", 20000, 20000, 0, 16),
        "dev": ("fresh_synthetic", 1516672, 90000, 8, 64),
        "confirm": ("fresh_synthetic", 1516672, 90000, 8, 64),
        "verify": ("reproduction", 90000, 90000, 0, 64),
        "score": ("reproduction", 0, 90000, 0, 48),
        "summary": ("reproduction", 0, 0, 0, 128),
    }[kind]

    def total(k, local=False):
        return sum(r.get(k, 0) for r in rows if not local or r["phase"] == phase)

    assert total("q", True) + q <= L["phase_max_classifier_rows"][phase]
    assert total("checks") + checks <= 12000000 and total("fits") + fits <= 192
    assert total("mb") + mb < 7500 and size() + mb * 1048576 < 7500 * 1048576
    sec = (
        L["phase_max_cpu_seconds"][phase]
        - total("cpu", True)
        - (300 if phase == "historical_and_fixtures" else 0)
    )
    wall = 86000 - total("wall")
    assert min(sec, wall) > 60
    d = D / job
    start = time.monotonic()
    pre = cpu()
    log(
        job=job,
        event="reserve",
        phase=phase,
        q=q,
        checks=checks,
        fits=fits,
        updates=300 * fits,
        examples=38400 * fits,
        mb=mb,
    )
    d.mkdir()
    env = dict(
        {k: os.environ[k] for k in ("PATH", "HOME", "LANG") if k in os.environ},
        TMPDIR=str(d),
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        CUDA_VISIBLE_DEVICES="",
        PYTHONHASHSEED="0",
    )

    def restrict():
        resource.setrlimit(resource.RLIMIT_FSIZE, (mb * 1048576, mb * 1048576))
        resource.setrlimit(resource.RLIMIT_CPU, (int(sec) - 5, int(sec) - 4))

    peak = 0
    status = -1
    try:
        with (d / "stdout").open("xb") as out:
            p = subprocess.Popen(
                [
                    sys.executable,
                    "-B",
                    f"campaigns/045/{kind if not fits else 'panel'}.py",
                    str(d),
                ],
                env=env,
                stdout=out,
                stderr=subprocess.STDOUT,
                preexec_fn=restrict,  # noqa: PLW1509 - single-threaded supervisor
                start_new_session=True,
            )
            root = psutil.Process(p.pid)
            while p.poll() is None:
                try:
                    peak = max(
                        peak,
                        sum(
                            x.memory_info().rss
                            for x in [root, *root.children(recursive=True)]
                        ),
                    )
                    t = root.cpu_times()
                    used = t.user + t.system + t.children_user + t.children_system
                    if (
                        peak > 6 * 2**30
                        or time.monotonic() - start > min(wall, sec) - 15
                        or used > sec - 15
                        or sum(x.stat().st_size for x in d.rglob("*") if x.is_file())
                        > mb * 1048576
                    ):
                        os.killpg(p.pid, 9)
                except psutil.NoSuchProcess:
                    pass
                time.sleep(0.1)
            status = p.returncode
    finally:
        log(
            job=job,
            phase=phase,
            event="end",
            status=status,
            cpu=cpu() - pre,
            wall=time.monotonic() - start,
            peak=peak,
            disk=size(),
        )
    print(job, status, round(cpu() - pre, 2), flush=True)
    if status:
        sys.exit(1)


for job in sys.argv[1:]:
    execute(job)
