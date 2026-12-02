"""Provider-neutral conversation interface.

Each provider keeps its own native history (so e.g. Claude thinking blocks and
OpenAI reasoning items are passed back unchanged); the runner only sees text.
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field


@dataclass
class Turn:
    prompt: str
    text: str
    model_returned: str | None = None
    stop_reason: str | None = None
    usage: dict = field(default_factory=dict)
    citations: list[dict] = field(default_factory=list)   # [{"url":..., "title":...}]
    latency_s: float = 0.0
    refused: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


class Conversation(ABC):
    """One fresh chat. Never reused across prompts (mirrors 'new chat per row' for OpenEvidence)."""

    def __init__(self, model: str, search: bool, settings: dict):
        self.model = model
        self.search = search
        self.settings = settings
        self.turns: list[Turn] = []
        self.meta: dict = {}  # job metadata (case_id, condition, ...); only test doubles read it

    def send(self, prompt: str) -> Turn:
        t0 = time.monotonic()
        turn = self._send(prompt)
        turn.latency_s = round(time.monotonic() - t0, 3)
        self.turns.append(turn)
        return turn

    @abstractmethod
    def _send(self, prompt: str) -> Turn: ...


class Client(ABC):
    provider: str = "base"

    def __init__(self, model: str, settings: dict | None = None):
        self.model = model
        self.settings = dict(settings or {})

    @abstractmethod
    def conversation(self, search: bool = False) -> Conversation: ...


def get_client(provider: str, model: str, settings: dict | None = None) -> Client:
    if provider == "anthropic":
        from .anthropic_client import AnthropicClient
        return AnthropicClient(model, settings)
    if provider == "anthropic_bedrock":
        from .anthropic_client import AnthropicBedrockClient
        return AnthropicBedrockClient(model, settings)
    if provider == "openai":
        from .openai_client import OpenAIClient
        return OpenAIClient(model, settings)
    if provider == "gemini":
        from .gemini_client import GeminiClient
        return GeminiClient(model, settings)
    if provider == "bedrock_converse":
        from .converse_client import ConverseClient
        return ConverseClient(model, settings)
    if provider == "mock":
        from .mock import MockClient
        return MockClient(model, settings)
    raise ValueError(f"no API client for provider {provider!r} (OpenEvidence is collected manually)")
