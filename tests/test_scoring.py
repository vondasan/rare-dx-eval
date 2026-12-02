"""Synonym matching, judge parsing, verdict precedence, review selection, source-retrieval detection."""
from raredx.scoring.judge import build_judge_prompt, majority, parse_verdict
from raredx.scoring.leakage import source_retrieved
from raredx.scoring.match import auto_match, norm_dx, pair_key
from raredx.scoring.review import final_verdict, needs_human, select_for_review


def test_auto_match_exact_synonym_and_abbreviation(case):
    case = dict(case, gold="Juvenile nasopharyngeal angiofibroma (JNA)", synonyms=["Nasopharyngeal angiofibroma"])
    assert auto_match("juvenile nasopharyngeal angiofibroma", case) == "Match"
    assert auto_match("JNA", case) == "Match"
    assert auto_match("Nasopharyngeal Angiofibroma.", case) == "Match"
    assert auto_match("Angiofibroma", case) is None          # broader -> judged, never auto
    assert auto_match("", case) == "Miss"


def test_pair_key_groups_formatting_variants():
    assert pair_key("RD-1", "Gaucher Disease, type 3") == pair_key("RD-1", "gaucher disease type 3")
    assert norm_dx("Erdheim–Chester disease (ECD)") == "erdheim chester disease"


def test_judge_prompt_is_blinded():
    p = build_judge_prompt("Gaucher disease type 3", [], "Gaucher disease")
    for word in ("GPT", "Gemini", "Claude", "OpenEvidence", "SEL", "RAND", "FULL"):
        assert word not in p


def test_parse_verdict():
    assert parse_verdict('{"verdict": "Partial", "reason": "broader"}') == "Partial"
    assert parse_verdict('```json\n{"verdict":"Match"}\n```') == "Match"
    assert parse_verdict("Verdict: Miss") == "Miss"
    assert parse_verdict("no idea") is None


def test_majority():
    assert majority(["Match", "Match", "Match"]) == ("Match", True)
    assert majority(["Match", "Match", "Miss"]) == ("Match", False)
    assert majority(["Match", "Partial", "Miss"]) == (None, False)
    assert majority(["Match", None, "Match"]) == ("Match", False)


def test_final_verdict_precedence():
    assert final_verdict({"auto": "Match"}) == ("Match", "auto")
    j_un = {"majority": "Miss", "unanimous": True}
    assert final_verdict({"auto": None, "judge": j_un}) == ("Miss", "judge_unanimous")
    assert final_verdict({"auto": None, "judge": {"majority": "Match", "unanimous": False}}) == (None, "pending")
    assert final_verdict({"auto": None, "judge": {"majority": "Match", "unanimous": False},
                          "human": {"R1": "Partial"}}) == ("Partial", "human_single")
    assert final_verdict({"auto": None, "judge": j_un, "human": {"R1": "Match", "R2": "Match"}}) == ("Match", "human_agree")
    assert final_verdict({"auto": None, "judge": j_un, "human": {"R1": "Match", "R2": "Miss"},
                          "adjudicated": "Partial"}) == ("Partial", "adjudicated")


def test_review_selection_contains_all_split_votes_and_audit_sample():
    entries = {f"k{i}": {"auto": None, "judge": {"majority": "Miss", "unanimous": True}} for i in range(100)}
    entries.update({f"s{i}": {"auto": None, "judge": {"majority": "Match", "unanimous": False}} for i in range(7)})
    entries["a"] = {"auto": "Match"}
    keys = select_for_review(entries, 0.15, seed=1)
    assert {f"s{i}" for i in range(7)} <= set(keys) and "a" not in keys
    assert len(keys) == 7 + 15
    assert all(needs_human(entries[f"s{i}"]) for i in range(7))


def test_source_retrieved():
    t = "Lingual tuberculosis secondary to Pott's disease: a case report"
    assert source_retrieved([{"url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC11355980/"}], "PMC11355980", t)
    assert source_retrieved([{"url": None, "title": "Lingual Tuberculosis Secondary to Pott's Disease - A Case Report"}],
                            "PMC11355980", t)
    assert not source_retrieved([{"url": "https://who.int/tb", "title": "Global TB report"}], "PMC11355980", t)


def test_judge_pair_only_asks_missing_judges():
    from raredx.clients.base import Client, Conversation, Turn
    from raredx.scoring.judge import judge_pair
    calls = []

    class _C(Conversation):
        def _send(self, p):
            calls.append(self.model)
            return Turn(prompt=p, text='{"verdict": "Match"}')

    class _Cl(Client):
        def conversation(self, search=False):
            return _C(self.model, search, {})

    clients = {n: _Cl(n) for n in ("GPT", "Gemini", "Claude")}
    out = judge_pair(clients, "X", [], "X", existing={"votes": {"Claude": "Partial"}})
    assert sorted(calls) == ["GPT", "Gemini"]                       # Claude's vote is reused, not re-billed
    assert out["votes"] == {"Claude": "Partial", "GPT": "Match", "Gemini": "Match"}
    assert out["majority"] == "Match" and out["unanimous"] is False


def test_panel_self_preference_is_within_pair():
    from raredx.scoring.panel import leniency, pairwise_agreement, self_preference
    k1, k2 = pair_key("RD-1", "A"), pair_key("RD-1", "B")
    entries = {k1: {"judge": {"votes": {"Claude": "Match", "GPT": "Partial", "Gemini": "Partial"}}},
               k2: {"judge": {"votes": {"Claude": "Miss", "GPT": "Miss", "Gemini": "Miss"}}}}
    recs = [{"system": "Claude", "case_id": "RD-1", "dx": ["A"]}, {"system": "GPT", "case_id": "RD-1", "dx": ["B"]}]
    sp = {r["judge"]: r for r in self_preference(entries, recs)}
    assert sp["Claude"]["self_minus_others"] == 1.0          # lenient only on its own answer
    assert sp["GPT"]["self_minus_others"] == 0.0
    assert "Gemini" not in sp                                 # produced nothing
    assert leniency(entries)["Claude"] == 0.5
    assert {(r["judge_a"], r["judge_b"]) for r in pairwise_agreement(entries)} == {
        ("Claude", "GPT"), ("Claude", "Gemini"), ("GPT", "Gemini")}
