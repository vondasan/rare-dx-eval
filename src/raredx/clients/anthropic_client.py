"""Claude via the official Anthropic Python SDK (Messages API).

Study-specific choices (documented in docs/SYSTEMS.md):
* Model id is fixed (default claude-opus-5-5). Server-side refusal *fallbacks are
  deliberately NOT enabled*: a fallback would silently answer with a different
  model and confound the system comparison. Refusals are logged instead.
* Opus 5.5 always thinks (thinking cannot be disabled; temperature is not
  accepted), so `effort` is the only decoding control; it is pinned in config.
* The full assistant `content` (incl. thinking blocks) is appended to history
  unchanged for the SEL second turn (append-only history).
* Search arm: web_search_20260209 with `blocked_domains` (PMC/PubMed/etc.) so the
  source case report cannot be retrieved directly.
"""
from __future__ import annotations

from .base import Client, Conversation, Turn

MAX_PAUSE_CONTINUATIONS = 5


def extract_text(content) -> str:
    return "".join(getattr(b, "text", "") for b in content if getattr(b, "type", None) == "text").strip()


def extract_citations(content) -> list[dict]:
    out, seen = [], set()
    for b in content:
        btype = getattr(b, "type", None)
        if btype == "web_search_tool_result":
            results = getattr(b, "content", None)
            if isinstance(results, list):  # an error result is an object, not a list
                for r in results:
                    url = getattr(r, "url", None)
                    if url and url not in seen:
                        seen.add(url)
                        out.append({"url": url, "title": getattr(r, "title", None), "kind": "search_result"})
        elif btype == "text":
            for c in getattr(b, "citations", None) or []:
                url = getattr(c, "url", None)
                if url and url not in seen:
                    seen.add(url)
                    out.append({"url": url, "title": getattr(c, "title", None), "kind": "cited"})
    return out


class AnthropicConversation(Conversation):
    def __init__(self, client, model, search, settings):
        super().__init__(model, search, settings)
        self._client = client
        self._messages: list[dict] = []

    def _request_kwargs(self) -> dict:
        kw = {
            "model": self.model,
            "max_tokens": int(self.settings.get("max_output_tokens", 16000)),
            "messages": self._messages,
        }
        if self.settings.get("effort"):
            kw["output_config"] = {"effort": self.settings["effort"]}
        if self.search:
            tool = {"type": "web_search_20260209", "name": "web_search", "max_uses": 5}
            if self.settings.get("blocked_domains"):
                tool["blocked_domains"] = list(self.settings["blocked_domains"])
            kw["tools"] = [tool]
        return kw

    def _send(self, prompt: str) -> Turn:
        self._messages.append({"role": "user", "content": prompt})
        resp = self._client.messages.create(**self._request_kwargs())
        contents = list(resp.content)
        n = 0
        while resp.stop_reason == "pause_turn" and n < MAX_PAUSE_CONTINUATIONS:
            # Server-side tool loop paused: re-send with the partial assistant turn; it resumes.
            self._messages.append({"role": "assistant", "content": contents})
            resp = self._client.messages.create(**self._request_kwargs())
            self._messages.pop()
            contents += list(resp.content)
            n += 1
        self._messages.append({"role": "assistant", "content": contents})
        usage = resp.usage.model_dump() if hasattr(resp.usage, "model_dump") else dict(vars(resp.usage))
        return Turn(prompt=prompt, text=extract_text(contents), model_returned=resp.model,
                    stop_reason=resp.stop_reason, usage=usage, citations=extract_citations(contents),
                    refused=resp.stop_reason == "refusal")


class AnthropicClient(Client):
    provider = "anthropic"

    def __init__(self, model, settings=None):
        super().__init__(model, settings)
        import os

        import anthropic  # imported lazily so tests/offline use need no SDK
        key = os.environ.get(self.settings.get("api_key_env", "ANTHROPIC_API_KEY")) or None
        base = os.environ.get(self.settings.get("base_url_env", "ANTHROPIC_BASE_URL")) or None
        # base_url=None -> api.anthropic.com. A Harvard API-portal key needs the portal's base URL instead.
        self._sdk = anthropic.Anthropic(api_key=key, base_url=base)

    def conversation(self, search: bool = False) -> Conversation:
        return AnthropicConversation(self._sdk, self.model, search, self.settings)


class AnthropicBedrockClient(Client):
    """Claude on Amazon Bedrock. Two routes, chosen by whether a gateway base URL is set:

    1. **Harvard API Portal gateway** (HUIT "AI Services - AWS Bedrock API"), when the env var named by
       `base_url_env` (default HUIT_BEDROCK_BASE_URL) is set, e.g. https://apis.huit.harvard.edu/ais-bedrock-llm/v2.
       Uses the Bedrock *InvokeModel* client (`AnthropicBedrock`) with the portal key sent as
       `Authorization: Bearer <key>` - the same setup HUIT documents for Claude Code
       (ANTHROPIC_BEDROCK_BASE_URL + key, Bedrock auth skipped). Model ids are Bedrock ids as listed
       by the portal, e.g. `us.anthropic.claude-opus-4-5-20251101-v1:0`.
    2. **Direct AWS account** (no gateway URL): `AnthropicBedrockMantle` (bedrock-mantle Messages endpoint).

    * Model ids carry the `anthropic.` prefix, e.g. `anthropic.claude-opus-5-5`; model access must be
      enabled for the AWS account (Opus 5.5 is not open to all customers by default).
    * Auth: a Bedrock API key in AWS_BEARER_TOKEN_BEDROCK (configurable via `api_key_env`) takes
      priority; otherwise the AWS credential chain (AWS_ACCESS_KEY_ID/SECRET/SESSION_TOKEN, profile).
    * Bedrock does NOT support server-side tools (web search/fetch, code execution), so Claude
      cannot take part in the search-parity arm on this route. Server-side fallbacks are also
      unavailable (we don't use them anyway).
    """
    provider = "anthropic_bedrock"

    def __init__(self, model, settings=None):
        super().__init__(model, settings)
        import os

        from anthropic import AnthropicBedrock, AnthropicBedrockMantle
        region = os.environ.get(self.settings.get("region_env", "AWS_REGION")) or "us-east-1"
        key = os.environ.get(self.settings.get("api_key_env", "AWS_BEARER_TOKEN_BEDROCK")) or None
        gateway = os.environ.get(self.settings.get("base_url_env", "HUIT_BEDROCK_BASE_URL")) or None
        if gateway:
            if not key:
                raise RuntimeError(f"{self.settings.get('api_key_env')} (the API Portal key) is not set (see .env)")
            self.route = "huit-gateway"
            self._sdk = AnthropicBedrock(aws_region=region, api_key=key, base_url=gateway)
        else:
            self.route = "aws-mantle"
            self._sdk = AnthropicBedrockMantle(aws_region=region, api_key=key)

    def conversation(self, search: bool = False) -> Conversation:
        if search:
            raise RuntimeError("Claude on Amazon Bedrock has no web search tool; it is excluded from the "
                               "search arm (config: search_arm.systems).")
        return AnthropicConversation(self._sdk, self.model, False, self.settings)
