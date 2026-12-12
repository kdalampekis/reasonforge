"""Provider-neutral offline bridge. A trusted caller owns evidence and execution."""

import json
from typing import Literal, Protocol

from pydantic import Field

from ..core import Record
from ..probability import circuits as pc
from ..probability.learning import (
    repair_probabilistic_circuit,
    train_probabilistic_circuit,
)

PROBABILITY_TOOLS = {
    f.__name__: f
    for f in (
        pc.compile_sdd,
        pc.learn_psdd,
        pc.weighted_model_count,
        pc.compile_arithmetic_circuit,
        pc.compute_marginals,
        pc.compute_mpe,
        pc.probabilistic_reason,
        pc.reason_coverage,
        pc.probabilistic_counterexample,
        pc.dependency_risk,
        pc.repair_psdd,
        pc.bayes_network,
        pc.em_step,
        train_probabilistic_circuit,
        repair_probabilistic_circuit,
    )
}


class Proposal(Record):
    action: str
    hypothesis: str = Field(max_length=350)


class Transport(Protocol):
    def complete(self, prompt: str, *, max_tokens: int) -> str: ...


def parse(text: str, choices: list[str]) -> Proposal:
    proposal = Proposal.model_validate_json(text)
    if proposal.action not in choices:
        raise ValueError("unauthorized action")
    return proposal


class Bridge:
    def __init__(
        self,
        mode: Literal["single", "team", "memory"],
        clients: dict[str, Transport],
        config: dict,
    ):
        self.mode = mode
        self.clients = clients
        self.config = config
        self.calls = 0

    def ask(
        self, role: str, task: str, choices: list[str], data: dict, history: list
    ) -> Proposal:
        if self.calls >= self.config["provider_requests"]:
            raise RuntimeError("request budget")
        target = "generalist" if self.mode == "single" else role
        packet = {
            "role": target,
            "task": task,
            "goal": self.config["goal"],
            "instructions": self.config["decision"],
            "evidence": data,
            "choices": choices,
            "history": history[-3:] if self.mode == "memory" else [],
        }
        prompt = json.dumps(packet, sort_keys=True)
        if len(prompt.encode()) > self.config["max_input_tokens"]:
            raise ValueError("prompt byte cap")
        self.calls += 1
        return parse(
            self.clients[target].complete(
                prompt, max_tokens=self.config["max_output_tokens"]
            ),
            choices,
        )
