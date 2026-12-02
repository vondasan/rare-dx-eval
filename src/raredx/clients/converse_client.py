"""Bedrock Converse API over plain REST via the HUIT gateway (used for non-Anthropic Bedrock models,
e.g. ``openai.gpt-oss-120b-1:0``, our neutral perturbation generator / automatic reviewer).

POST {HUIT_BEDROCK_BASE_URL}/model/{model_id}/converse  with  Authorization: Bearer <HUIT_API_KEY>.
"""
from __future__ import annotations

import gzip
import json
import os
import urllib.error
import urllib.parse
import urllib.request

from .base import Client, Conversation, Turn


class ConverseConversation(Conversation):
    def __init__(self, model, search, settings, base_url, api_key, post=None):
        super().__init__(model, search, settings)
        self._url = f"{base_url.rstrip('/')}/model/{urllib.parse.quote(model, safe='')}/converse"
        self._key = api_key
        self._post = post or self._http_post
        self.messages: list[dict] = []

    def _http_post(self, body: dict) -> dict:
        req = urllib.request.Request(self._url, data=json.dumps(body).encode(), method="POST",
                                     headers={"Authorization": f"Bearer {self._key}",
                                              "Content-Type": "application/json", "User-Agent": "raredx/0.1"})
        try:
            with urllib.request.urlopen(req, timeout=float(self.settings.get("timeout_s", 180))) as r:
                raw = r.read()
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"Converse HTTP {e.code}: {e.read()[:300]!r}") from None
        return json.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)

    def _send(self, prompt: str) -> Turn:
        self.messages.append({"role": "user", "content": [{"text": prompt}]})
        body = {"messages": self.messages,
                "inferenceConfig": {"maxTokens": int(self.settings.get("max_output_tokens", 4000))}}
        if self.settings.get("temperature") is not None:
            body["inferenceConfig"]["temperature"] = float(self.settings["temperature"])
        resp = self._post(body)
        msg = (resp.get("output") or {}).get("message") or {"role": "assistant", "content": []}
        self.messages.append({"role": "assistant", "content": [c for c in msg.get("content", []) if "text" in c]})
        text = "".join(c.get("text", "") for c in msg.get("content", []))
        u = resp.get("usage") or {}
        return Turn(prompt=prompt, text=text.strip(), model_returned=self.model, stop_reason=resp.get("stopReason"),
                    usage={"input_tokens": u.get("inputTokens", 0), "output_tokens": u.get("outputTokens", 0)},
                    refused=resp.get("stopReason") == "content_filtered")


class ConverseClient(Client):
    provider = "bedrock_converse"

    def __init__(self, model, settings=None):
        super().__init__(model, settings)
        self._base = os.environ.get(self.settings.get("base_url_env", "HUIT_BEDROCK_BASE_URL"))
        self._key = os.environ.get(self.settings.get("api_key_env", "HUIT_API_KEY"))
        if not (self._base and self._key):
            raise RuntimeError("HUIT_BEDROCK_BASE_URL / HUIT_API_KEY not set")

    def conversation(self, search: bool = False) -> Conversation:
        if search:
            raise RuntimeError("no search on Bedrock Converse")
        return ConverseConversation(self.model, False, self.settings, self._base, self._key)
