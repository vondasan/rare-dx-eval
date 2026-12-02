"""Gemini clients.

Two transports, chosen by config:
* ``base_url_env`` set (HUIT API Portal Gemini proxy, Vertex backend) -> plain REST
  ``POST {base}/models/{model}:generateContent`` with ``Authorization: Bearer <HUIT_API_KEY>``.
  The client keeps the native history itself and sends the model's content parts back
  unchanged (incl. thought signatures), so multi-turn behaves like the SDK chat.
* otherwise -> the official Google Gen AI SDK (`google-genai`) with a Google AI Studio key.

Search arm: Google Search grounding. The Gemini API has no domain block-list, and grounding
chunk URIs are redirect links, so source detection uses the chunk *titles* (scoring/leakage.py).
"""
from __future__ import annotations

import gzip
import json
import os
import urllib.error
import urllib.request

from .base import Client, Conversation, Turn

_REFUSAL_FINISH = ("SAFETY", "PROHIBITED", "BLOCKLIST", "SPII", "RECITATION")


def extract_citations(resp) -> list[dict]:
    """SDK response object -> citations."""
    out = []
    for cand in getattr(resp, "candidates", None) or []:
        gm = getattr(cand, "grounding_metadata", None)
        for ch in (getattr(gm, "grounding_chunks", None) or []) if gm else []:
            web = getattr(ch, "web", None)
            if web is not None:
                out.append({"url": getattr(web, "uri", None), "title": getattr(web, "title", None), "kind": "grounding"})
    return out


def extract_citations_json(resp: dict) -> list[dict]:
    """REST JSON response -> citations."""
    out = []
    for cand in resp.get("candidates") or []:
        for ch in (cand.get("groundingMetadata") or {}).get("groundingChunks") or []:
            web = ch.get("web")
            if web:
                out.append({"url": web.get("uri"), "title": web.get("title"), "kind": "grounding"})
    return out


def normalize_usage(um: dict) -> dict:
    """Keep the raw usageMetadata and add input/output totals; thinking tokens are billed as output."""
    u = dict(um or {})
    u["input_tokens"] = int(um.get("promptTokenCount") or 0)
    u["output_tokens"] = int(um.get("candidatesTokenCount") or 0) + int(um.get("thoughtsTokenCount") or 0)
    return u


# ---------------------------------------------------------------- REST (HUIT proxy)
class GeminiRestConversation(Conversation):
    def __init__(self, model, search, settings, base_url: str, api_key: str, post=None):
        super().__init__(model, search, settings)
        self._url = f"{base_url.rstrip('/')}/models/{model}:generateContent"
        self._key = api_key
        self._post = post or self._http_post
        self.contents: list[dict] = []

    def request_body(self) -> dict:
        gen = {"maxOutputTokens": int(self.settings.get("max_output_tokens", 16000))}
        if self.settings.get("thinking_level"):
            gen["thinkingConfig"] = {"thinkingLevel": self.settings["thinking_level"]}
        body = {"contents": self.contents, "generationConfig": gen}
        if self.search:
            body["tools"] = [{"googleSearch": {}}]
        return body

    def _http_post(self, body: dict) -> dict:
        req = urllib.request.Request(
            self._url, data=json.dumps(body).encode(), method="POST",
            headers={"Authorization": f"Bearer {self._key}", "Content-Type": "application/json",
                     "User-Agent": "raredx/0.1"})  # gateway firewall rejects urllib's default UA
        timeout = float(self.settings.get("timeout_s", 300))
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read()
        except urllib.error.HTTPError as e:  # surface status for the runner's retry log
            raise RuntimeError(f"Gemini HTTP {e.code}: {e.read()[:300]!r}") from None
        if raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        return json.loads(raw)

    def _send(self, prompt: str) -> Turn:
        self.contents.append({"role": "user", "parts": [{"text": prompt}]})
        resp = self._post(self.request_body())
        cand = (resp.get("candidates") or [{}])[0]
        content = cand.get("content") or {"role": "model", "parts": []}
        content.setdefault("role", "model")
        self.contents.append(content)  # parts sent back unchanged (thought signatures)
        text = "".join(p.get("text", "") for p in content.get("parts") or [] if not p.get("thought"))
        finish = cand.get("finishReason") or (resp.get("promptFeedback") or {}).get("blockReason")
        return Turn(prompt=prompt, text=text.strip(), model_returned=resp.get("modelVersion"),
                    stop_reason=finish, usage=normalize_usage(resp.get("usageMetadata") or {}),
                    citations=extract_citations_json(resp),
                    refused=bool(finish and any(f in finish for f in _REFUSAL_FINISH)))


# ---------------------------------------------------------------- SDK (Google AI Studio)
class GeminiConversation(Conversation):
    def __init__(self, sdk, model, search, settings):
        super().__init__(model, search, settings)
        from google.genai import types
        cfg = {"max_output_tokens": int(settings.get("max_output_tokens", 16000))}
        if search:
            cfg["tools"] = [types.Tool(google_search=types.GoogleSearch())]
        self._chat = sdk.chats.create(model=model, config=types.GenerateContentConfig(**cfg))

    def _send(self, prompt: str) -> Turn:
        resp = self._chat.send_message(prompt)
        cand = (resp.candidates or [None])[0]
        finish = str(getattr(cand, "finish_reason", None)) if cand is not None else None
        usage = resp.usage_metadata.model_dump() if getattr(resp, "usage_metadata", None) is not None else {}
        return Turn(prompt=prompt, text=(resp.text or "").strip(), model_returned=getattr(resp, "model_version", None),
                    stop_reason=finish, usage=usage, citations=extract_citations(resp),
                    refused=bool(finish and ("SAFETY" in finish or "PROHIBITED" in finish)))


class GeminiClient(Client):
    provider = "gemini"

    def __init__(self, model, settings=None):
        super().__init__(model, settings)
        key = os.environ.get(self.settings.get("api_key_env", "GEMINI_API_KEY"))
        base = os.environ.get(self.settings.get("base_url_env", "")) if self.settings.get("base_url_env") else None
        if base:
            if not key:
                raise RuntimeError(f"{self.settings.get('api_key_env')} is not set")
            self.route, self._base, self._key = "huit-proxy", base, key
        else:
            from google import genai
            self.route = "ai-studio"
            self._sdk = genai.Client(api_key=key or None)

    def conversation(self, search: bool = False) -> Conversation:
        if self.route == "huit-proxy":
            return GeminiRestConversation(self.model, search, self.settings, self._base, self._key)
        return GeminiConversation(self._sdk, self.model, search, self.settings)
