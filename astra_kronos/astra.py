# Edited manually.
"""GPT-6.3 Astra client.

Sends one forecast packet, receives one decision that is guaranteed to match
`schemas/astra_decision.schema.json` (strict structured output).

Two wire formats are supported:
* "responses": OpenAI's Responses API (default for api.openai.com)
* "chat": the Chat Completions format used by OpenRouter and other OpenAI-compatible hosts

Every reply is cached on disk by a hash of the request, so a backtest re-run costs nothing
and is reproducible.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from importlib import resources
from pathlib import Path

DEFAULT_MODEL = "gpt-6.3-astra"
DEFAULT_BASE_URL = "https://api.openai.com/v1"
# USD per 1M tokens (standard tier, as listed at launch). Override with ASTRA_PRICE_IN / ASTRA_PRICE_OUT.
DEFAULT_PRICE_IN = 8.0
DEFAULT_PRICE_OUT = 40.0


def load_prompt() -> str:
    return resources.files("astra_kronos").joinpath("prompts/astra_system.md").read_text(encoding="utf-8")


def load_schema() -> dict:
    return json.loads(resources.files("astra_kronos").joinpath("schemas/astra_decision.schema.json").read_text(encoding="utf-8"))


@dataclass
class AstraDecision:
    decision: str
    confidence: int
    size_multiplier: float
    stop: float | None
    target: float | None
    path_read: str
    context_read: str
    thesis: str
    risks: list
    invalidation: str
    model: str = DEFAULT_MODEL
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    cached: bool = False
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_json(cls, data: dict, **meta) -> "AstraDecision":
        schema = load_schema()
        missing = [k for k in schema["required"] if k not in data]
        if missing:
            raise ValueError(f"Astra reply is missing {missing}")
        if data["decision"] not in schema["properties"]["decision"]["enum"]:
            raise ValueError(f"unknown decision {data['decision']!r}")
        return cls(
            decision=data["decision"], confidence=int(max(0, min(100, data["confidence"]))),
            size_multiplier=float(data["size_multiplier"]),
            stop=None if data["stop"] is None else float(data["stop"]),
            target=None if data["target"] is None else float(data["target"]),
            path_read=data["path_read"], context_read=data["context_read"], thesis=data["thesis"],
            risks=list(data["risks"])[:3], invalidation=data["invalidation"], **meta,
        )

    def unscale(self, scale: float) -> "AstraDecision":
        """Convert stop and target back from a rebased (blind) price scale."""
        if scale == 1.0:
            return self
        d = asdict(self)
        d["stop"] = None if self.stop is None else self.stop / scale
        d["target"] = None if self.target is None else self.target / scale
        return AstraDecision(**d)

    def to_dict(self) -> dict:
        return asdict(self)


class AstraError(RuntimeError):
    pass


class AstraClient:
    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        api_style: str | None = None,
        reasoning_effort: str | None = None,
        cache_dir: str | Path | None = ".cache/astra",
        timeout: float = 300.0,
        max_retries: int = 4,
        price_in: float | None = None,
        price_out: float | None = None,
        transport=None,
    ):
        self.model = model or os.environ.get("ASTRA_MODEL", DEFAULT_MODEL)
        self.api_key = api_key or os.environ.get("ASTRA_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = (base_url or os.environ.get("ASTRA_BASE_URL", DEFAULT_BASE_URL)).rstrip("/")
        style = api_style or os.environ.get("ASTRA_API_STYLE", "auto")
        if style == "auto":
            style = "responses" if "api.openai.com" in self.base_url else "chat"
        if style not in ("responses", "chat"):
            raise ValueError("api_style must be 'responses', 'chat' or 'auto'")
        self.api_style = style
        self.reasoning_effort = reasoning_effort or os.environ.get("ASTRA_REASONING_EFFORT") or None
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.timeout = timeout
        self.max_retries = max_retries
        self.price_in = price_in if price_in is not None else float(os.environ.get("ASTRA_PRICE_IN", DEFAULT_PRICE_IN))
        self.price_out = price_out if price_out is not None else float(os.environ.get("ASTRA_PRICE_OUT", DEFAULT_PRICE_OUT))
        self.transport = transport or self._post
        self.total_cost = 0.0
        self.calls = 0

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    # ---- request ---------------------------------------------------------------------------
    def build_request(self, packet: dict) -> tuple[str, dict]:
        instructions = load_prompt()
        user = "Forecast packet:\n" + json.dumps(packet, separators=(",", ":"))
        schema = load_schema()
        if self.api_style == "responses":
            body = {
                "model": self.model,
                "instructions": instructions,
                "input": user,
                "text": {"format": {"type": "json_schema", "name": "astra_decision", "schema": schema, "strict": True}},
            }
            if self.reasoning_effort:
                body["reasoning"] = {"effort": self.reasoning_effort}
            return f"{self.base_url}/responses", body
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": instructions}, {"role": "user", "content": user}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "astra_decision", "schema": schema, "strict": True}},
        }
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        return f"{self.base_url}/chat/completions", body

    # ---- response --------------------------------------------------------------------------
    def parse_response(self, response: dict) -> tuple[str, int, int]:
        if self.api_style == "responses":
            text = response.get("output_text") or ""
            if not text:
                for item in response.get("output", []):
                    if item.get("type") != "message":
                        continue
                    for c in item.get("content", []):
                        if c.get("type") == "output_text":
                            text += c.get("text", "")
                        elif c.get("type") == "refusal":
                            raise AstraError("model refused: " + c.get("refusal", ""))
            usage = response.get("usage") or {}
            return text, int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))
        choice = (response.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        if msg.get("refusal"):
            raise AstraError("model refused: " + msg["refusal"])
        usage = response.get("usage") or {}
        return msg.get("content") or "", int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))

    # ---- call ------------------------------------------------------------------------------
    def _post(self, url: str, body: dict) -> dict:
        if not self.api_key:
            raise AstraError("no API key: set OPENAI_API_KEY (or ASTRA_API_KEY)")
        data = json.dumps(body).encode()
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        last = ""
        for attempt in range(self.max_retries):
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read())
            except urllib.error.HTTPError as err:
                last = f"HTTP {err.code}: {err.read().decode(errors='replace')[:400]}"
                if err.code == 429 or err.code >= 500:
                    time.sleep(min(60, 2 ** attempt * 2))
                    continue
                raise AstraError(last) from None
            except (urllib.error.URLError, TimeoutError) as err:
                last = str(err)
                time.sleep(min(60, 2 ** attempt * 2))
        raise AstraError(f"gave up after {self.max_retries} attempts: {last}")

    def decide(self, packet: dict) -> AstraDecision:
        url, body = self.build_request(packet)
        key = hashlib.sha256(json.dumps([url, body], sort_keys=True).encode()).hexdigest()[:32]
        cache_file = self.cache_dir / f"{key}.json" if self.cache_dir else None
        if cache_file and cache_file.exists():
            cached = json.loads(cache_file.read_text())
            return AstraDecision.from_json(cached["decision"], model=self.model, cached=True,
                                           input_tokens=cached.get("input_tokens", 0),
                                           output_tokens=cached.get("output_tokens", 0))
        response = self.transport(url, body)
        text, tin, tout = self.parse_response(response)
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            raise AstraError(f"reply is not JSON: {text[:200]!r}") from None
        cost = tin / 1e6 * self.price_in + tout / 1e6 * self.price_out
        decision = AstraDecision.from_json(data, model=self.model, input_tokens=tin, output_tokens=tout, cost_usd=cost)
        self.total_cost += cost
        self.calls += 1
        if cache_file:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps({"decision": data, "input_tokens": tin, "output_tokens": tout}))
        return decision
