import http.client
import json
from pathlib import Path

from ..memory import atomic


def loopback(route: str, payload: dict | None = None, timeout: int = 25) -> dict:
    if route not in ("/api/tags", "/api/generate"):
        raise ValueError("unsupported route")
    conn = http.client.HTTPConnection("127.0.0.1", 11434, timeout=timeout)
    try:
        conn.request(
            "POST" if payload else "GET",
            route,
            json.dumps(payload) if payload else None,
            {"Content-Type": "application/json"},
        )
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(response.status)
        return json.loads(response.read(1000000))
    finally:
        conn.close()


class LocalModel:
    def __init__(self, cfg: dict, out: Path, seed: int):
        self.cfg = cfg
        self.out = out
        self.seed = seed
        self.n = 0
        if (
            cfg["model"] != "qwen2.5:3b"
            or cfg["api_usd"] != 0
            or not any(
                m["name"] == cfg["model"] and m["digest"] == cfg["digest"]
                for m in loopback("/api/tags")["models"]
            )
        ):
            raise ValueError("unmatched local model")

    def complete(self, prompt: str, *, max_tokens: int) -> str:
        if self.n >= self.cfg["provider_requests"] or max_tokens > 96:
            raise RuntimeError("budget")
        task = json.loads(prompt)
        schema = {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": task["choices"]},
                "hypothesis": {"type": "string", "maxLength": 200},
            },
            "required": ["action", "hypothesis"],
            "additionalProperties": False,
        }
        payload = {
            "model": self.cfg["model"],
            "prompt": prompt,
            "system": self.cfg["roles"][task["role"]]
            + " Respond only with action from choices and a hypothesis under 20 words.",
            "format": schema,
            "stream": False,
            "options": {
                "num_ctx": 4096,
                "temperature": 0,
                "seed": self.seed,
                "num_predict": max_tokens,
            },
        }
        self.n += 1
        path = self.out / f"request_{self.n}.json"
        atomic(path, payload)
        result = loopback("/api/generate", payload, self.cfg["timeout"])
        result.pop("context", None)
        atomic(self.out / f"response_{self.n}.json", result)
        if (
            not result["done"]
            or result["eval_count"] > max_tokens
            or result["prompt_eval_count"] > self.cfg["max_input_tokens"]
        ):
            raise RuntimeError("invalid completion")
        return result["response"]
