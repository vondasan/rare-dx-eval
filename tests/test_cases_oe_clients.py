"""Sampling, pilot integrity, OpenEvidence sheet round-trip, client request building, config guard."""
import json
import csv
from types import SimpleNamespace

import pytest

from conftest import LEGACY, RAW, make_case
from raredx.cases import assign_ids, leak_severity, stratified_sample
from raredx.config import load_config


# ---------------------------------------------------------------- sampling
def _elig(n_sys=5, per=12):
    out = []
    for s in range(n_sys):
        for i in range(per):
            out.append({"pmcid": f"P{s}{i:02d}", "system": f"S{s}", "disease_key": f"d{s}-{i % 4}"})
    return out


def test_stratified_sample_quota_disease_cap_and_pins():
    pinned = [{"pmcid": "PIN1", "system": "S0", "disease_key": "d0-0"}]
    chosen = stratified_sample(_elig(), pinned, 20, max_per_disease=2, seed=42)
    assert len(chosen) == 20 and chosen[0]["pmcid"] == "PIN1"
    from collections import Counter
    assert max(Counter(c["disease_key"] for c in chosen).values()) <= 2
    assert set(Counter(c["system"] for c in chosen).values()) == {4}
    assert [c["pmcid"] for c in chosen] == [c["pmcid"] for c in stratified_sample(_elig(), pinned, 20, 2, 42)]


def test_small_systems_donate_slack():
    elig = _elig(n_sys=3, per=12) + [{"pmcid": "TINY", "system": "S9", "disease_key": "t"}]
    chosen = stratified_sample(elig, [], 20, max_per_disease=3, seed=1)
    assert len(chosen) == 20 and any(c["pmcid"] == "TINY" for c in chosen)


def test_assign_ids_keeps_pilot_ids():
    chosen = [{"pmcid": "A", "system": "x"}, {"pmcid": "B", "system": "y"}, {"pmcid": "C", "system": "x"}]
    out = assign_ids(chosen, {"B": "RD-002"}, 3)
    assert {c["pmcid"]: c["case_id"] for c in out} == {"A": "RD-001", "B": "RD-002", "C": "RD-003"}


def test_leak_severity():
    assert leak_severity([]) is None
    assert leak_severity(["tetanus"]) == "hard"
    assert leak_severity(["icp"]) == "soft"


# ---------------------------------------------------------------- pilot integrity (real data)
@pytest.mark.skipif(not LEGACY.exists(), reason="legacy pilot sheet not present")
def test_pilot_prompts_regenerate_byte_identical():
    from raredx.pilot import parse_legacy_sheet
    from raredx.prompts import full_prompt, rand_prompt, sel_turn1
    pilot = parse_legacy_sheet(LEGACY)
    assert len(pilot) == 30
    rows = {(r["case_id"], r["condition"]): r["prompt_turn1"] for r in csv.DictReader(open(LEGACY, encoding="utf-8"))}
    for cid, c in pilot.items():
        assert full_prompt(c) == rows[(cid, "FULL")]
        assert sel_turn1(c) == rows[(cid, "SEL")]
        assert rand_prompt(c, c["rand_pair_r1"]) == rows[(cid, "RAND")]


@pytest.mark.skipif(not (LEGACY.exists() and RAW.exists()), reason="data not present")
def test_pilot_cases_match_unique_medr_records():
    from raredx.io import read_json
    from raredx.medr import parse_case_summary
    from raredx.pilot import match_to_medr, parse_legacy_sheet
    raw = read_json(RAW)
    stems = {k: parse_case_summary(k, v["generate_case"]["case_summary"]).stem_text()
             for k, v in raw.items() if v["checked_rare_disease"]}
    m = match_to_medr(parse_legacy_sheet(LEGACY), stems)
    assert len({x["pmcid"] for x in m.values()}) == 30
    assert min(x["similarity"] for x in m.values()) > 0.9


# ---------------------------------------------------------------- OpenEvidence sheet
def test_oe_sheet_roundtrip(tmp_path):
    from raredx.oe import ingest_sheet, make_sheet, turn2_text
    cases = [make_case(f"RD-{i:03d}") for i in (1, 2)]
    path = tmp_path / "oe.csv"
    assert make_sheet(cases, 1, ["FULL", "SEL", "RAND"], ["AB", "CD"], 42, path) == 6
    rows = list(csv.DictReader(open(path)))
    assert {r["collector"] for r in rows} == {"AB", "CD"}
    for r in rows:
        r["raw_response"] = "1. Gaucher disease type 3 [1]\n2. Fabry disease\n3. Lymphoma"
        r["citations"] = "Some review | https://example.org/x"
        if r["condition"] == "SEL":
            r["choices"] = "B, F"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    recs, problems = ingest_sheet(path, {c["case_id"]: c for c in cases})
    assert len(recs) == 6 and not problems
    sel = next(r for r in recs if r["condition"] == "SEL")
    assert sel["choices"] == [1, 5] and sel["dx"][0] == "Gaucher disease type 3" and sel["search"] is True
    assert "result of genetic testing" in turn2_text(cases[0], ["B", "F"])
    with pytest.raises(ValueError):
        turn2_text(cases[0], ["B", "B"])


# ---------------------------------------------------------------- clients (no network)
def test_anthropic_request_and_extraction():
    from raredx.clients.anthropic_client import AnthropicConversation, extract_citations, extract_text
    conv = AnthropicConversation(None, "claude-opus-5-5", True,
                                 {"effort": "medium", "blocked_domains": ["ncbi.nlm.nih.gov"]})
    kw = conv._request_kwargs()
    assert kw["output_config"] == {"effort": "medium"}
    assert kw["tools"][0]["type"] == "web_search_20260209"
    assert kw["tools"][0]["blocked_domains"] == ["ncbi.nlm.nih.gov"]
    assert "temperature" not in kw and "thinking" not in kw and "fallbacks" not in kw
    content = [SimpleNamespace(type="thinking", thinking=""),
               SimpleNamespace(type="web_search_tool_result",
                               content=[SimpleNamespace(url="https://a.org", title="A")]),
               SimpleNamespace(type="text", text="1. X", citations=[SimpleNamespace(url="https://b.org", title="B")])]
    assert extract_text(content) == "1. X"
    assert [c["url"] for c in extract_citations(content)] == ["https://a.org", "https://b.org"]


def test_anthropic_no_tools_without_search():
    from raredx.clients.anthropic_client import AnthropicConversation
    assert "tools" not in AnthropicConversation(None, "claude-opus-5-5", False, {})._request_kwargs()


def test_openai_request_and_citations():
    from raredx.clients.openai_client import OpenAIConversation, extract_citations
    conv = OpenAIConversation(None, "gpt-x", True, {"reasoning_effort": "medium"})
    kw = conv.request_kwargs("hi")
    assert kw["tools"] == [{"type": "web_search"}] and kw["reasoning"] == {"effort": "medium"}
    conv._prev_id = "resp_1"
    assert conv.request_kwargs("again")["previous_response_id"] == "resp_1"
    resp = SimpleNamespace(output=[SimpleNamespace(type="message", content=[SimpleNamespace(
        annotations=[SimpleNamespace(type="url_citation", url="https://c.org", title="C")])])])
    assert extract_citations(resp)[0]["url"] == "https://c.org"


def test_config_refuses_placeholder_models(monkeypatch):
    cfg = load_config()
    monkeypatch.delenv("GPT_MODEL", raising=False)   # .env may set a model override
    import copy
    raw = copy.deepcopy(cfg.raw)
    raw["systems"]["GPT"]["model"] = "REPLACE_ME"
    with pytest.raises(ValueError):
        type(cfg)(raw=raw, root=cfg.root).assert_runnable("GPT")
    raw["systems"]["GPT"]["model"] = "my-gpt-deployment"
    type(cfg)(raw=raw, root=cfg.root).assert_runnable("GPT")


# ---------------------------------------------------------------- Bedrock / env handling
def test_openai_client_history_mode_resends_text_without_store():
    from raredx.clients.openai_client import OpenAIConversation

    class _Resp:
        def __init__(self, text):
            self.id, self.output_text, self.output, self.model = "r", text, [], "us.openai.gpt-x"
            self.usage, self.status, self.incomplete_details = None, "completed", None

    sent = []

    class _SDK:
        class responses:
            @staticmethod
            def create(**kw):
                sent.append(kw)
                return _Resp("CHOICES: A, B" if len(sent) == 1 else "1. X\n2. Y\n3. Z")

    conv = OpenAIConversation(_SDK, "us.openai.gpt-x", False, {"history_mode": "client"})
    conv.send("turn one")
    conv.send("turn two")
    assert sent[1]["store"] is False and "previous_response_id" not in sent[1]
    assert [m["content"] for m in sent[1]["input"]] == ["turn one", "CHOICES: A, B", "turn two"]
    assert sent[1]["model"] == "us.openai.gpt-x"  # Bedrock runtime needs the model on every request


def test_resolve_endpoint_requires_mantle_for_search(monkeypatch):
    from raredx.clients.openai_client import resolve_endpoint
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://bedrock-runtime.us-east-1.amazonaws.com/openai/v1")
    monkeypatch.delenv("OPENAI_SEARCH_BASE_URL", raising=False)
    assert resolve_endpoint({}, False)[0].startswith("https://bedrock-runtime")
    with pytest.raises(RuntimeError):
        resolve_endpoint({}, True)
    monkeypatch.setenv("OPENAI_SEARCH_BASE_URL", "https://bedrock-mantle.us-east-1.api.aws/v1")
    assert "mantle" in resolve_endpoint({}, True)[0]


def test_load_env_does_not_override_shell(tmp_path, monkeypatch):
    from raredx.config import load_env
    f = tmp_path / ".env"
    f.write_text('# c\nA_TEST_KEY="x"\nexport B_TEST_KEY=y\nEMPTY_TEST_KEY=\n')
    monkeypatch.setenv("B_TEST_KEY", "shell")
    monkeypatch.delenv("A_TEST_KEY", raising=False)
    loaded = load_env(f)
    import os
    assert os.environ["A_TEST_KEY"] == "x" and os.environ["B_TEST_KEY"] == "shell"
    assert "EMPTY_TEST_KEY" not in loaded
    monkeypatch.delenv("A_TEST_KEY")


def test_bedrock_claude_client(monkeypatch):
    from raredx.clients import get_client
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "dummy")
    monkeypatch.delenv("HUIT_BEDROCK_BASE_URL", raising=False)
    c = get_client("anthropic_bedrock", "anthropic.claude-opus-5-5", {"effort": "medium"})
    assert c.route == "aws-mantle"
    assert "bedrock-mantle.us-east-1.api.aws/anthropic" in str(c._sdk.base_url)
    kw = c.conversation(search=False)._request_kwargs()
    assert kw["model"] == "anthropic.claude-opus-5-5" and kw["output_config"] == {"effort": "medium"}
    assert "tools" not in kw
    with pytest.raises(RuntimeError):
        c.conversation(search=True)


def test_search_arm_excludes_claude_on_bedrock():
    cfg = load_config()
    if cfg.system("Claude")["provider"] == "anthropic_bedrock":
        assert "Claude" not in cfg["search_arm"]["systems"]


def test_bedrock_claude_via_huit_gateway(monkeypatch):
    import httpx2
    from raredx.clients import get_client
    monkeypatch.setenv("HUIT_API_KEY", "portal-key")
    monkeypatch.setenv("HUIT_BEDROCK_BASE_URL", "https://apis.huit.harvard.edu/ais-bedrock-llm/v2")
    c = get_client("anthropic_bedrock", "us.anthropic.claude-opus-4-5-20251101-v1:0",
                   {"api_key_env": "HUIT_API_KEY", "base_url_env": "HUIT_BEDROCK_BASE_URL"})
    assert c.route == "huit-gateway"
    assert str(c._sdk.base_url).startswith("https://apis.huit.harvard.edu/ais-bedrock-llm/v2")
    req = httpx2.Request("POST", "https://apis.huit.harvard.edu/ais-bedrock-llm/v2/model/x/invoke")
    c._sdk._prepare_request(req)
    assert req.headers["Authorization"] == "Bearer portal-key"   # no SigV4 signing on the gateway route


# ---------------------------------------------------------------- Gemini REST (HUIT proxy)
def test_gemini_rest_multiturn_history_usage_and_citations():
    from raredx.clients.gemini_client import GeminiRestConversation
    bodies = []

    def fake_post(body):
        bodies.append(json.loads(json.dumps(body)))
        n = len(bodies)
        return {"modelVersion": "gemini-x", "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 3,
                                                              "thoughtsTokenCount": 7},
                "candidates": [{"finishReason": "STOP", "content": {"role": "model", "parts": [
                    {"text": "thinking", "thought": True}, {"text": f"A{n}", "thoughtSignature": "sig"}]},
                    "groundingMetadata": {"groundingChunks": [{"web": {"uri": "https://r", "title": "T"}}]}}]}

    conv = GeminiRestConversation("gemini-x", True, {"thinking_level": "medium"}, "https://b/v1beta", "k",
                                  post=fake_post)
    t1, t2 = conv.send("q1"), conv.send("q2")
    assert (t1.text, t2.text) == ("A1", "A2")
    assert t1.usage["input_tokens"] == 10 and t1.usage["output_tokens"] == 10
    assert t1.citations == [{"url": "https://r", "title": "T", "kind": "grounding"}]
    assert bodies[0]["tools"] == [{"googleSearch": {}}]
    assert bodies[0]["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "medium"}
    # second request carries the full native history, model parts (with signature) unchanged
    assert [c["role"] for c in bodies[1]["contents"]] == ["user", "model", "user"]
    assert bodies[1]["contents"][1]["parts"][1]["thoughtSignature"] == "sig"


def test_gemini_rest_safety_block_is_refusal():
    from raredx.clients.gemini_client import GeminiRestConversation
    conv = GeminiRestConversation("g", False, {}, "https://b", "k",
                                  post=lambda b: {"promptFeedback": {"blockReason": "SAFETY"}})
    t = conv.send("q")
    assert t.refused and t.text == ""
