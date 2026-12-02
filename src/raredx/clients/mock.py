"""Deterministic offline client for tests and dry runs (no network, no cost).

Behaviour is controlled by settings:
  accuracy:   probability the gold label is ranked first (needs settings['gold'] map)
  bad_format: probability the first reply is malformed (exercises the re-ask path)
"""
from __future__ import annotations

import random
import re

from .base import Client, Conversation, Turn


class MockConversation(Conversation):
    def __init__(self, model, search, settings, rng):
        super().__init__(model, search, settings)
        self._rng = rng

    def _send(self, prompt: str) -> Turn:
        s, rng = self.settings, self._rng
        malformed = rng.random() < s.get("bad_format", 0.0) and not self.turns
        if "CHOICES: <letter>" in prompt:  # SEL turn 1 or its re-ask
            letters = re.findall(r"^([A-Z])\. ", prompt, flags=re.M) or re.findall(
                r"^([A-Z])\. ", self.turns[0].prompt if self.turns else "", flags=re.M)
            text = "Let me think about which tests matter most." if malformed else "CHOICES: " + ", ".join(sorted(rng.sample(letters, 2)))
        else:
            case_id = self.meta.get("case_id")
            gold = s.get("gold", {}).get(case_id, "Unknown disease")
            dx = [gold, "Sarcoidosis", "Lymphoma"] if rng.random() < s.get("accuracy", 0.5) else ["Sarcoidosis", "Lymphoma", gold]
            text = "Probably sarcoidosis." if malformed else "\n".join(f"{i}. {d}" for i, d in enumerate(dx, 1))
        cites = [{"url": "https://example.org/review", "title": "Review", "kind": "cited"}] if self.search else []
        return Turn(prompt=prompt, text=text, model_returned=self.model, stop_reason="end_turn",
                    usage={"input_tokens": len(prompt) // 4, "output_tokens": len(text) // 4}, citations=cites)


class MockClient(Client):
    provider = "mock"

    def __init__(self, model, settings=None):
        super().__init__(model, settings)
        self._rng = random.Random(self.settings.get("seed", 0))

    def conversation(self, search: bool = False) -> Conversation:
        return MockConversation(self.model, search, self.settings, self._rng)
