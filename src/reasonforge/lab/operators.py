"""Trusted, offline coordinator. The provider receives summaries and returns proposals only."""

import argparse
import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
import torch
from pydantic import Field, model_validator

from ..core import Record, Result, Table, array_id, digest
from ..counterexamples import oracle
from ..data import world
from ..experiment import metrics
from ..explain import families, greedy, independence
from ..memory import atomic, event, lock
from ..p3.domain import Reason, failures, reasons
from ..solver import exact
from ..training import checkpoint, network, quantize
from .geometry import Case, fit_case

Role = Literal[
    "pi", "xai", "verifier", "domain", "counterexample", "neural", "evaluator"
]
Method = Literal[
    "continued", "multi", "keep_1", "hard", "rank2", "projected", "distill"
]


class Proposal(Record):
    methods: tuple[Method, ...] = Field(min_length=1, max_length=4)

    @model_validator(mode="after")
    def unique(self):
        if len(set(self.methods)) != len(self.methods):
            raise ValueError("duplicate job")
        return self


class Budget(Record):
    seed: Literal[11, 23, 37, 53, 71] = 11
    calls: int = Field(default=32, ge=1, le=40, strict=True)
    jobs: int = Field(default=3, ge=1, le=4, strict=True)
    updates: int = Field(default=60, ge=1, le=60, strict=True)
    seconds: int = Field(default=120, ge=1, le=300, strict=True)
    rounds: Literal[1] = 1
    api_usd: Literal[0] = 0


class Request(Record):
    tool: str
    method: Method | None = None


class Identity(Record):
    model: str
    table: str
    domain: str
    precision: Literal["dyadic-256-first"] = "dyadic-256-first"


class Explanation(Record):
    sample: int
    label: int
    fixed: tuple[int, ...]
    values: tuple[int, ...]
    table: str


class Family(Record):
    terms: tuple[tuple[int, ...], ...]
    complete: bool


class Prediction(Record):
    sample: int
    label: int


class Diagnosis(Record):
    table: str
    status: Literal["PROVED", "REFUTED"]
    pair: tuple[int, int] | None


class Witness(Record):
    row: int
    source: int
    truth: int
    predicted: int
    matched: tuple[int, ...]
    split: Literal["repair"] = "repair"


class Evidence(Record):
    examples: tuple[Witness, ...]
    oracle: Literal["D0-v1"] = "D0-v1"


class Intervention(Record):
    method: Method
    parent: str
    evidence: str
    seed: int
    steps: int


class Candidate(Record):
    model: str
    table: str
    config: Intervention
    trace_hash: str


class Evaluation(Record):
    method: Method
    checkpoint: str
    independent: float
    iid: float
    new_failures: int
    eliminated: bool
    accepted: bool


class Ranking(Record):
    selected: Method | None
    evaluated: tuple[Evaluation, ...]


class History(Record):
    records: tuple[Evaluation, ...]


class Provider(Protocol):
    def propose(self, history: History) -> dict: ...


class DeterministicPolicy:
    def propose(self, history: History) -> dict:
        return {"methods": ["continued", "multi", "keep_1"]}


REGISTRY: dict[str, tuple[Role, type[Record]]] = {
    "inspect_model": ("pi", Identity),
    "predict": ("xai", Prediction),
    "extract_reason": ("xai", Explanation),
    "enumerate_reasons": ("xai", Family),
    "verify_property": ("verifier", Result),
    "diagnose_bias": ("verifier", Diagnosis),
    "discover_counterexamples": ("counterexample", Evidence),
    "validate_semantics": ("domain", Evidence),
    "propose_training": ("neural", Intervention),
    "train_candidate": ("neural", Candidate),
    "evaluate_candidate": ("evaluator", Evaluation),
    "compare_candidates": ("evaluator", Ranking),
    "search_memory": ("pi", History),
}
BRANCH = {"propose_training", "train_candidate", "evaluate_candidate"}


def checked_summary(file: Path) -> Ranking:
    result = Ranking.model_validate_json(file.read_text())
    with sqlite3.connect(f"file:{file.parent / 'memory.db'}?mode=ro", uri=True) as db:
        saved = db.execute(
            "select payload from ledger where state='compare_candidates'"
        ).fetchall()
    if len(saved) != 1 or json.loads(saved[0][0])["result"] != result.model_dump(
        mode="json"
    ):
        raise ValueError("summary disagrees with ledger")
    for v in result.evaluated:
        if digest((file.parent / f"{v.method}.pt").read_bytes()) != v.checkpoint:
            raise ValueError("tampered")
    return result


def history(root: Path) -> History:
    rows: list[Evaluation] = []
    for file in sorted(root.glob("*/summary.json")):
        result = checked_summary(file)
        rows.extend(result.evaluated)
    return History(records=tuple(rows[-40:]))


class Laboratory:
    """One fixed D0 parent per campaign. Only the trusted process owns this object."""

    def __init__(self, root: Path, budget: Budget):
        self.root = root
        self.budget = budget
        self.start = time.monotonic()
        self.count = 0
        seed = budget.seed
        self.base = Path(f"artifacts/pilot_v1/D0_planted_{seed}")
        self.d = world("D0")
        record = json.loads((self.base / "done.json").read_text())
        for name in ("splits.npz", "evidence.json"):
            if digest((self.base / name).read_bytes()) != record["hashes"][name]:
                raise ValueError("pilot evidence digest")
        self.sha = record["rows"][0]["model"]
        self.net = self._read(self.base / "I0.pt", self.sha)
        self.table = Table(self.d.X, exact(self.d.X, quantize(self.net)).argmax(1))
        self.identity = Identity(
            model=self.sha, table=self.table.id, domain=array_id(self.d.X)
        )
        self.j = json.loads((self.base / "evidence.json").read_text())["sample"]
        if self.d.split[self.j] != "repair":
            raise ValueError("discovery split")
        self.train = np.load(self.base / "splits.npz")["train"]
        self.outputs: dict[tuple[str, Method | None], Record] = {}
        self.jobs: set[Method] = set()
        self.plan: Proposal | None = None

    def _read(self, path: Path, sha: str) -> torch.nn.Sequential:
        if digest(path.read_bytes()) != sha:
            raise ValueError("checkpoint digest")
        net = network(12, self.budget.seed)
        net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        return net

    def _deadline(self) -> None:
        if time.monotonic() - self.start >= self.budget.seconds:
            raise TimeoutError("campaign")

    def call(self, role: Role, req: Request) -> Record:
        self._deadline()
        if self.count >= self.budget.calls:
            raise RuntimeError("calls exhausted")
        self.count += 1
        tool, m = req.tool, req.method
        if tool not in REGISTRY or REGISTRY[tool][0] != role:
            raise PermissionError(tool)
        if (tool in BRANCH) != (m is not None):
            raise ValueError("branch")
        if m and (self.plan is None or m not in self.plan.methods):
            raise PermissionError("outside plan")
        if (tool, m) in self.outputs:
            raise RuntimeError("duplicate call")
        t = time.monotonic()
        result = REGISTRY[tool][1].model_validate(self._execute(tool, m))
        self._deadline()
        self.outputs[tool, m] = result
        event(
            self.root,
            m or "parent",
            tool,
            role=role,
            call=self.count,
            seconds=time.monotonic() - t,
            result=result.model_dump(mode="json"),
        )
        return result

    def _execute(self, tool: str, m: Method | None) -> Record:
        t, j, d = self.table, self.j, self.d

        def get(name, arm=None):
            if (name, arm) not in self.outputs:
                raise RuntimeError(f"requires {name}")
            return self.outputs[name, arm]

        if tool == "search_memory":
            return history(self.root.parent)
        if tool == "inspect_model":
            return self.identity
        get("inspect_model")
        if tool == "predict":
            return Prediction(sample=j, label=int(t.y[j]))
        if tool == "extract_reason":
            get("predict")
            S = greedy(t, j)
            return Explanation(
                sample=j,
                label=int(t.y[j]),
                fixed=S,
                values=tuple(t.X[j, list(S)].tolist()),
                table=t.id,
            )
        r = get("extract_reason")
        if tool == "enumerate_reasons":
            f = families(t, j)
            return Family(terms=tuple(f["minimal"]), complete=f["complete"])
        if tool == "verify_property":
            return t.check(t.X[j], r.fixed, r.label)
        if tool == "diagnose_bias":
            return Diagnosis(table=t.id, **independence(t, d.mask))
        if get("verify_property").status != "PROVED":
            raise RuntimeError("unverified")
        if tool == "discover_counterexamples":
            pool = np.load(self.base / "splits.npz")["repair"]
            self.rs = reasons(d, t.y, [j] + [int(i) for i in pool if i != j][:7])
            ids = failures(d, t.y, self.rs)
            return Evidence(
                examples=tuple(
                    Witness(
                        row=i,
                        source=d.source[i],
                        truth=d.y[i],
                        predicted=t.y[i],
                        matched=tuple(
                            k for k, r0 in enumerate(self.rs) if r0.mask(d)[i]
                        ),
                    )
                    for i in ids
                )
            )
        if tool == "validate_semantics":
            e = get("discover_counterexamples")
            for w in e.examples:
                if (
                    d.split[w.row] != "repair"
                    or d.source[w.row] != w.source
                    or oracle(d.X[w.row]) != w.truth
                    or t.y[w.row] != w.predicted
                    or w.predicted == w.truth
                    or not w.matched
                ):
                    raise RuntimeError("invalid evidence")
            return e
        evidence = get("validate_semantics")
        if not evidence.examples:
            raise RuntimeError("no witnesses")
        if tool == "compare_candidates":
            if not self.plan:
                raise RuntimeError("missing plan")
            reports = tuple(get("evaluate_candidate", arm) for arm in self.plan.methods)
            best = max(
                (v for v in reports if v.accepted),
                key=lambda v: v.independent,
                default=None,
            )
            return Ranking(selected=best.method if best else None, evaluated=reports)
        if not m:
            raise ValueError("method")
        if tool == "propose_training":
            return Intervention(
                method=m,
                parent=self.sha,
                evidence=digest(evidence.model_dump()),
                seed=self.budget.seed,
                steps=self.budget.updates,
            )
        path = self.root / f"{m}.pt"
        if tool == "train_candidate":
            config = get("propose_training", m)
            if len(self.jobs) >= self.budget.jobs:
                raise RuntimeError("jobs exhausted")
            self.jobs.add(m)
            case = Case(
                d,
                self.net,
                self.train,
                self.budget.seed,
                Reason(j, r.fixed, r.label),
                {"multi": np.array([w.row for w in evidence.examples])},
            )
            net, trace = fit_case(case, m, self.budget.updates)
            checkpoint(net, path)
            atomic(self.root / f"{m}.json", trace)
            return Candidate(
                model=digest(path.read_bytes()),
                table=Table(d.X, exact(d.X, quantize(net)).argmax(1)).id,
                config=config,
                trace_hash=digest(trace),
            )
        c = get("train_candidate", m)
        net = self._read(path, c.model)
        new = Table(d.X, exact(d.X, quantize(net)).argmax(1))
        if c.table != new.id:
            raise ValueError("wrong function")
        proof = new.check(t.X[j], r.fixed, r.label)
        idx = np.load(self.base / "splits.npz")
        sets = {k: idx[k] for k in ("iid", "independent", "reverse")}
        if any(not np.all(d.split[i] == "dev") for i in sets.values()):
            raise PermissionError("protocol")
        b = metrics(d, t.y, sets, t.y)
        score = metrics(d, new.y, sets, t.y)
        ok = (
            proof.status == "REFUTED"
            and score["iid"] >= b["iid"] - 0.02
            and score["independent"] > b["independent"]
            and not score["new_failures"]
        )
        event(self.root, m, "target_recheck", proof=proof.model_dump(), model=c.model)
        return Evaluation(
            method=m,
            checkpoint=c.model,
            independent=score["independent"],
            iid=score["iid"],
            new_failures=len(score["new_failures"]),
            eliminated=proof.status == "REFUTED",
            accepted=ok,
        )


@dataclass(frozen=True)
class Operator:
    role: Role

    def invoke(
        self, lab: Laboratory, name: str, method: Method | None = None
    ) -> Record:
        return lab.call(self.role, Request(tool=name, method=method))


def run(root: Path, budget: Budget, provider: Provider) -> Ranking:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with lock(root):
        key = digest(
            [
                budget.model_dump(),
                type(provider).__name__,
                {
                    str(p.relative_to(Path(__file__).parents[1])): digest(
                        p.read_bytes()
                    )
                    for p in Path(__file__).parents[1].rglob("*.py")
                },
                digest(
                    Path(
                        f"artifacts/pilot_v1/D0_planted_{budget.seed}/done.json"
                    ).read_bytes()
                ),
            ]
        )
        path = root / key
        summary = path / "summary.json"
        if summary.exists():
            return checked_summary(summary)
        if path.exists():
            raise RuntimeError("prior incomplete job, use a fresh campaign root")
        path.mkdir()
        event(
            path,
            "parent",
            "CREATED",
            budget=budget.model_dump(),
            policy=type(provider).__name__,
        )
        try:
            lab = Laboratory(path, budget)
            memory = lab.call("pi", Request(tool="search_memory"))
            assert isinstance(memory, History)
            lab.plan = Proposal.model_validate(provider.propose(memory))
            if len(lab.plan.methods) > budget.jobs:
                raise RuntimeError("jobs exhausted")
            event(
                path,
                "parent",
                "PLANNED",
                proposal=lab.plan.model_dump(),
                reason="bounded comparison under frozen development gate",
            )
            for name in (
                "inspect_model",
                "predict",
                "extract_reason",
                "enumerate_reasons",
                "verify_property",
                "diagnose_bias",
                "discover_counterexamples",
                "validate_semantics",
            ):
                Operator(REGISTRY[name][0]).invoke(lab, name)
            for m in lab.plan.methods:
                for name in (
                    "propose_training",
                    "train_candidate",
                    "evaluate_candidate",
                ):
                    Operator(REGISTRY[name][0]).invoke(lab, name, m)
            result = lab.call("evaluator", Request(tool="compare_candidates"))
            assert isinstance(result, Ranking)
            atomic(summary, result.model_dump(mode="json"))
            return result
        except Exception as exc:
            event(path, "parent", "ERROR", error=type(exc).__name__)
            raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    budget = (
        Budget.model_validate_json(args.config.read_text()) if args.config else Budget()
    )
    print(
        run(
            Path("artifacts/operators_v1"), budget, DeterministicPolicy()
        ).model_dump_json(indent=2)
    )


if __name__ == "__main__":
    main()
