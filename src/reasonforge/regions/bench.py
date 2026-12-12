"""Decision-only provider boundary for controlled offline development exercises."""

from typing import Protocol

from ..core import Record
from ..lab.operators import History


class Task(Record):
    name: str
    role: str
    choices: tuple[str, ...]
    evidence: tuple[tuple[float, ...], ...]
    history: tuple[tuple[str, float], ...] = ()


class Decision(Record):
    action: str


class Adapter(Protocol):
    def decide(self, task: Task) -> dict: ...


def choose(provider: Adapter, t: Task) -> str:
    a = Decision.model_validate(provider.decide(t)).action
    if a not in t.choices:
        raise ValueError("outside menu")
    return a


def frontier(points: list[tuple[float, float]]) -> list[int]:
    return [
        i
        for i, (a, b) in enumerate(points)
        if not any(x >= a and y <= b and (x > a or y < b) for x, y in points)
    ]


class Mock:
    def __init__(self, policy: str):
        if policy not in ("fixed", "generalist", "team", "memory"):
            raise ValueError(policy)
        self.policy = policy
        self.special = policy in ("team", "memory")

    def decide(self, task: Task) -> dict:
        actions = task.choices
        e = task.evidence
        best = actions[0]
        if self.policy != "fixed":
            if task.name == "AG1":
                best = actions[
                    max(
                        range(len(e)),
                        key=lambda i: (
                            (-e[i][0], e[i][1]) if self.special else (e[i][1],)
                        ),
                    )
                ]
            elif task.name == "AG2":
                best = actions[
                    max(range(len(e)), key=lambda i: e[i][int(self.special)])
                ]
            elif task.name in ("AG3", "AG9"):
                best = actions[-1] if self.special else actions[1]
                if self.policy == "memory" and task.history:
                    rewards = dict(task.history)
                    best = max(actions, key=lambda a: rewards.get(a, 0))
            elif task.name == "AG4" and e[0][0]:
                best = "abstain"
            elif task.name == "AG5" and e[0][0]:
                best = "anchor loss"
            elif task.name == "AG6" and e[0][0]:
                best = "change features"
            elif task.name == "AG7" and min(e[0]) == 0:
                best = "reject"
            elif task.name == "AG8":
                best = actions[
                    max(
                        range(len(e)),
                        key=lambda i: e[i][0] - (e[i][1] if self.special else 0),
                    )
                ]
        return {"action": best}

    def propose(self, history: History) -> dict:
        plans = {
            "fixed": ["continued", "multi", "rank2"],
            "generalist": ["multi", "projected", "distill"],
            "team": ["multi", "hard", "keep_1"],
        }
        plan = plans.get(self.policy, plans["team"])
        if self.policy == "memory" and history.records:

            def utility(m):
                records = [r for r in history.records if r.method == m]
                return sum(r.independent + r.accepted for r in records) / max(
                    1, len(records)
                )

            plan = sorted(plan, key=utility, reverse=True)[:2] + ["projected"]
        return {"methods": plan}
