"""Optional paid transport. No automatic credentials, retries or endpoint discovery."""

import http.client
import json
import re
import time
from collections.abc import Callable
from pathlib import Path

from ..core import digest
from ..discovery.scientist import parse
from ..memory import atomic, lock

# Uncached input and output microdollars/token, completion cap including reasoning.
SNAPSHOTS = {"gpt-4.1-2025-04-14": (2, 8, 96), "gpt-5.5-2026-04-23": (5, 30, 1024)}


class ProviderFailure(RuntimeError):
    pass


def https(host, body, secret):
    connection = http.client.HTTPSConnection(host, timeout=25)
    try:
        connection.request(
            "POST",
            "/v1/chat/completions",
            body,
            {"Content-Type": "application/json", "Authorization": "Bearer " + secret},
        )
        response = connection.getresponse()
        if response.status != 200:
            raise ProviderFailure("provider rejected request")
        return json.loads(response.read(65536))
    finally:
        connection.close()


class PaidChat:
    """Run only after verifying price ceilings, host and explicit owner authorization."""

    def __init__(
        self,
        cfg: dict,
        root: Path,
        episode: str,
        roles: dict,
        credential: Callable[[], str],
        send=https,
    ):
        if (
            cfg.get("enabled") is not True
            or not cfg.get("approved_model")
            or not re.fullmatch(
                r"[a-z0-9.-]+\.[a-z]{2,}", cfg.get("approved_host") or ""
            )
            or not 0 < cfg.get("approved_usd", 0) <= 30.24
        ):
            raise PermissionError("unapproved campaign")
        if not re.fullmatch(
            r"(single|team|memory)/(plain|shuffle|synonym|lean|distractor|[01]{3})/(11|23|37|53|71)",
            episode,
        ):
            raise ValueError("unknown episode")
        self.host = cfg["approved_host"]
        self.model = cfg["approved_model"]
        if self.model in SNAPSHOTS and self.host != "api.openai.com":
            raise PermissionError("snapshot host")
        self.cap = round(cfg["approved_usd"] * 1000000)
        self.root = root
        self.episode = episode
        self.roles = roles
        self.credential = credential
        self.send = send
        self.deadline = time.monotonic() + 195

    def complete(self, prompt: str, *, max_tokens: int) -> str:
        packet = json.loads(prompt)
        choices = packet["choices"]
        if len(prompt.encode()) > 3072 or not 1 <= max_tokens <= 96 or not choices:
            raise ProviderFailure("invalid request")
        schema = {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": choices},
                "hypothesis": {"type": "string"},
            },
            "additionalProperties": False,
            "required": ["action", "hypothesis"],
        }
        options: dict = {"temperature": 0}
        reserve = 44800
        completion = max_tokens
        if self.model in SNAPSHOTS:
            cost_in, cost_out, completion = SNAPSHOTS[self.model]
            reserve = 4096 * cost_in + completion * cost_out
            if completion > 96:
                options = {"reasoning_effort": "low"}
        body = json.dumps(
            {
                "model": self.model,
                "messages": [
                    {
                        "role": "system",
                        "content": self.roles[packet["role"]]
                        + " Respond only with action from choices and a hypothesis under 20 words.",
                    },
                    {"role": "user", "content": prompt},
                ],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "proposal",
                        "strict": True,
                        "schema": schema,
                    },
                },
                **options,
                "max_completion_tokens": completion,
            },
            ensure_ascii=False,
        ).encode()
        if len(body) > 4096:
            raise ProviderFailure("payload too large")
        with lock(self.root):
            file = self.root / "reservations.json"
            rows = json.loads(file.read_text()) if file.exists() else []
            if (
                time.monotonic() >= self.deadline
                or sum(r["reserved_micro_usd"] for r in rows) + reserve > self.cap
                or any(
                    "usage" not in r
                    or r["model"] != self.model
                    or r["host"] != self.host
                    for r in rows
                )
                or sum(r["episode"] == self.episode for r in rows) >= 9
            ):
                raise ProviderFailure("campaign halted")
            rows.append(
                {
                    "episode": self.episode,
                    "model": self.model,
                    "host": self.host,
                    "request_hash": digest(body),
                    "reserved_micro_usd": reserve,
                }
            )
            atomic(file, rows)
            # A pending entry blocks further requests even on timeout or process loss.
            try:
                secret = self.credential()
                if not secret or any(ord(c) < 33 or ord(c) > 126 for c in secret):
                    raise ValueError
                result = self.send(self.host, body, secret)
                if self.model in SNAPSHOTS and result["model"] != self.model:
                    raise ValueError
                usage = result["usage"]
                a, b = usage["prompt_tokens"], usage["completion_tokens"]
                choice = result["choices"][0]
                if (
                    type(a) is not int
                    or type(b) is not int
                    or not 0 < a <= 4096
                    or not 0 < b <= completion
                    or usage["total_tokens"] != a + b
                    or choice["finish_reason"] != "stop"
                    or time.monotonic() > self.deadline
                ):
                    raise ValueError
                text = choice["message"]["content"]
                if secret in text:
                    raise ValueError
                proposal = parse(text, choices)
            except (
                OSError,
                http.client.HTTPException,
                KeyError,
                IndexError,
                ValueError,
                TypeError,
                RuntimeError,
            ):
                pass
            else:
                rows[-1].update(usage=[a, b], action=proposal.action)
                atomic(file, rows)
                return text
            raise ProviderFailure("provider failure, reservation retained")
