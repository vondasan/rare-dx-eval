"""GPT via the official OpenAI Python SDK (Responses API).

Works against api.openai.com OR any OpenAI-compatible endpoint, notably
**OpenAI models on Amazon Bedrock** (Harvard's AWS/Bedrock access):

  main arm   : OPENAI_BASE_URL = https://bedrock-runtime.<region>.amazonaws.com/openai/v1
  search arm : OPENAI_SEARCH_BASE_URL = bedrock-mantle endpoint (bedrock-runtime has NO
               server-side tools, incl. web_search; mantle offers web_search "on supported models")
  key        : OPENAI_API_KEY = a Bedrock API key (NOT an OpenAI key)

Env var names are configurable per system in config/study.toml (api_key_env,
base_url_env, search_base_url_env).

history_mode
  "server": multi-turn via previous_response_id (reasoning items carried by the
            server; needs store=true, which Bedrock rejects under data-retention mode
            "none"). On Bedrock runtime the model must be sent on every request (we do).
  "client": stateless; the full text history is re-sent each turn (store=false).
            Use this if "server" errors. Reasoning items are not carried across turns.

The Responses API web_search tool has an allow-list but no block-list, so source
retrieval is detected post hoc from url_citation annotations (scoring/leakage.py).
"""
from __future__ import annotations

import os

from .base import Client, Conversation, Turn


def extract_citations(resp) -> list[dict]:
    out, seen = [], set()
    for item in getattr(resp, "output", None) or []:
        if getattr(item, "type", None) != "message":
            continue
        for part in getattr(item, "content", None) or []:
            for ann in getattr(part, "annotations", None) or []:
                if getattr(ann, "type", None) == "url_citation":
                    url = getattr(ann, "url", None)
                    if url and url not in seen:
                        seen.add(url)
                        out.append({"url": url, "title": getattr(ann, "title", None), "kind": "cited"})
    return out


class OpenAIConversation(Conversation):
    def __init__(self, sdk, model, search, settings):
        super().__init__(model, search, settings)
        self._sdk = sdk
        self._prev_id: str | None = None
        self._history: list[dict] = []   # used in client history mode
        self._mode = settings.get("history_mode", "server")
        if self._mode not in ("server", "client"):
            raise ValueError(f"history_mode must be 'server' or 'client', got {self._mode!r}")

    def request_kwargs(self, prompt: str) -> dict:
        if self._mode == "client":
            inp = self._history + [{"role": "user", "content": prompt}]
        else:
            inp = [{"role": "user", "content": prompt}]
        kw = {"model": self.model, "input": inp,
              "max_output_tokens": int(self.settings.get("max_output_tokens", 16000))}
        if self.settings.get("reasoning_effort"):
            kw["reasoning"] = {"effort": self.settings["reasoning_effort"]}
        if self._mode == "client":
            kw["store"] = False
        elif self._prev_id:
            kw["previous_response_id"] = self._prev_id
        if self.search:
            kw["tools"] = [{"type": "web_search"}]
        return kw

    def _send(self, prompt: str) -> Turn:
        resp = self._sdk.responses.create(**self.request_kwargs(prompt))
        text = (resp.output_text or "").strip()
        if self._mode == "client":
            self._history += [{"role": "user", "content": prompt}, {"role": "assistant", "content": text}]
        else:
            self._prev_id = resp.id
        usage = resp.usage.model_dump() if getattr(resp, "usage", None) is not None and hasattr(resp.usage, "model_dump") else {}
        status = getattr(resp, "status", None)
        incomplete = getattr(getattr(resp, "incomplete_details", None), "reason", None)
        return Turn(prompt=prompt, text=text, model_returned=getattr(resp, "model", None),
                    stop_reason=incomplete or status, usage=usage, citations=extract_citations(resp),
                    refused=any(getattr(p, "type", None) == "refusal"
                                for it in (resp.output or []) for p in (getattr(it, "content", None) or [])))


def resolve_endpoint(settings: dict, search: bool) -> tuple[str | None, str | None]:
    """(base_url, api_key) from the env var names configured for this system."""
    key = os.environ.get(settings.get("api_key_env", "OPENAI_API_KEY")) or None
    base = os.environ.get(settings.get("base_url_env", "OPENAI_BASE_URL")) or None
    if search:
        sbase = os.environ.get(settings.get("search_base_url_env", "OPENAI_SEARCH_BASE_URL")) or None
        if base and "bedrock-runtime" in base and not sbase:
            raise RuntimeError("Bedrock runtime has no web_search tool. Set OPENAI_SEARCH_BASE_URL to the "
                               "bedrock-mantle endpoint for the search arm (see .env.example).")
        base = sbase or base
    return base, key


class OpenAIClient(Client):
    provider = "openai"

    def __init__(self, model, settings=None):
        super().__init__(model, settings)
        from openai import OpenAI
        self._OpenAI = OpenAI
        self._sdks: dict[bool, object] = {}

    def _sdk(self, search: bool):
        if search not in self._sdks:
            base, key = resolve_endpoint(self.settings, search)
            if not key:
                raise RuntimeError(f"{self.settings.get('api_key_env', 'OPENAI_API_KEY')} is not set (see .env)")
            self._sdks[search] = self._OpenAI(api_key=key, base_url=base)
        return self._sdks[search]

    def conversation(self, search: bool = False) -> Conversation:
        return OpenAIConversation(self._sdk(search), self.model, search, self.settings)
