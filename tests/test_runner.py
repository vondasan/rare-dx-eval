"""Runner: protocol, resume, retries, intention-to-treat recording."""
from raredx.clients.base import Client, Conversation, Turn
from raredx.clients.mock import MockClient
from raredx.io import iter_jsonl
from raredx.runner import build_jobs, run_all, run_job


def _mock(cases, **kw):
    return MockClient("mock-x", {"accuracy": 1.0, "gold": {c["case_id"]: c["gold"] for c in cases}, **kw})


def test_jobs_cover_design_and_are_unique(cases):
    jobs = build_jobs("GPT", cases, ["FULL", "SEL", "RAND"], 3)
    assert len(jobs) == len(cases) * 9
    assert len({j.response_id for j in jobs}) == len(jobs)


def test_run_job_each_condition(case):
    client = _mock([case])
    for cond in ("FULL", "RAND", "SEL"):
        from raredx.runner import Job
        rec = run_job(client, Job("GPT", "main", case["case_id"], cond, 1), case, search=False, seed=42)
        assert rec["parse_ok"] and rec["dx"][0] == case["gold"]
        if cond == "SEL":
            assert rec["choices_ok"] and len(rec["choices"]) == 2 and len(rec["turns"]) == 2
        else:
            assert len(rec["turns"]) == 1
        if cond == "RAND":
            assert rec["revealed"] is not None


def test_pinned_rand_pair_used(case):
    from raredx.runner import Job
    case = dict(case, rand_pairs={"1": [0, 4]})
    rec = run_job(_mock([case]), Job("GPT", "main", case["case_id"], "RAND", 1), case, search=False, seed=42)
    assert rec["revealed"] == [0, 4]


def test_resume_does_not_duplicate(tmp_path, cases):
    client = _mock(cases)
    jobs = build_jobs("GPT", cases, ["FULL", "SEL", "RAND"], 1)
    by_id = {c["case_id"]: c for c in cases}
    out = tmp_path / "gpt.jsonl"
    s1 = run_all(client, jobs, by_id, out, search=False, seed=42, limit=10, log=lambda *_: None)
    assert s1["ok"] == 10
    s2 = run_all(client, jobs, by_id, out, search=False, seed=42, log=lambda *_: None)
    ids = [r["response_id"] for r in iter_jsonl(out)]
    assert len(ids) == len(set(ids)) == len(jobs) and s2["ok"] == len(jobs) - 10


def test_truncated_last_line_is_redone(tmp_path, cases):
    out = tmp_path / "x.jsonl"
    out.write_text('{"response_id": "broken"')  # simulated crash mid-write
    jobs = build_jobs("GPT", cases[:1], ["FULL"], 1)
    run_all(_mock(cases), jobs, {c["case_id"]: c for c in cases}, out, search=False, seed=42, log=lambda *_: None)
    assert [r["response_id"] for r in iter_jsonl(out)] == [jobs[0].response_id]


class _Flaky(Client):
    """Raises on the first call of every job, then behaves like the mock."""
    provider = "flaky"

    def __init__(self, inner):
        super().__init__("flaky")
        self.inner, self.calls = inner, 0

    def conversation(self, search=False):
        self.calls += 1
        if self.calls % 2 == 1:
            raise RuntimeError("HTTP 529 overloaded")
        return self.inner.conversation(search)


def test_api_errors_are_retried_not_recorded(tmp_path, cases):
    out = tmp_path / "f.jsonl"
    jobs = build_jobs("GPT", cases[:3], ["FULL"], 1)
    stats = run_all(_Flaky(_mock(cases)), jobs, {c["case_id"]: c for c in cases}, out, search=False, seed=42,
                    sleep=lambda s: None, log=lambda *_: None)
    assert stats["ok"] == 3 and stats["failed"] == 0
    assert len(list(iter_jsonl(out.with_suffix(".errors.jsonl")))) == 3


class _Stubborn(Conversation):
    def _send(self, prompt):
        return Turn(prompt=prompt, text="I cannot pick.", model_returned="stub")


class _StubbornClient(Client):
    def conversation(self, search=False):
        return _Stubborn(self.model, search, {})


def test_invalid_selection_recorded_as_failure(case):
    from raredx.runner import Job
    rec = run_job(_StubbornClient("stub"), Job("GPT", "main", case["case_id"], "SEL", 1), case, search=False, seed=42)
    assert rec["choices_ok"] is False and rec["parse_ok"] is False and rec["dx"] == []
    assert rec["format_retries"] == 1 and len(rec["turns"]) == 2  # one re-ask, then stop


def test_format_reask_once(case):
    from raredx.runner import Job
    client = _mock([case], bad_format=1.0)  # first reply always malformed
    rec = run_job(client, Job("GPT", "main", case["case_id"], "FULL", 1), case, search=False, seed=42)
    assert rec["format_retries"] == 1 and rec["parse_ok"]


def test_cost_tracking_and_budget_stop(tmp_path, cases):
    from raredx.runner import record_cost
    rec = {"turns": [{"usage": {"input_tokens": 1_000_000, "output_tokens": 100_000}}]}
    assert record_cost(rec, 2.0, 10.0) == 3.0
    jobs = build_jobs("GPT", cases, ["FULL"], 1)
    out = tmp_path / "b.jsonl"
    # mock usage ~ len/4 tokens; huge prices make every job "cost" > budget -> stops after the first
    stats = run_all(_mock(cases), jobs, {c["case_id"]: c for c in cases}, out, search=False, seed=42,
                    log=lambda *_: None, budget_usd=0.01, price_in=1e5, price_out=1e5)
    assert stats["stopped_on_budget"] and stats["ok"] == 1
    assert next(iter_jsonl(out))["est_cost_usd"] > 0


def test_projected_cost():
    from raredx.budget import projected_cost
    sc = {"price_in_per_mtok": 2.0, "price_out_per_mtok": 10.0}
    p = projected_cost(900, sc, ["FULL", "SEL", "RAND"])
    assert 2.0 < p < 6.0          # full Claude main arm with Sonnet 5.5 ~ $3.5
    assert projected_cost(0, sc, ["FULL"]) == 0.0


def test_parallel_workers_match_sequential(tmp_path, cases):
    jobs = build_jobs("GPT", cases, ["FULL", "SEL", "RAND", "STEM"], 2)
    by_id = {c["case_id"]: c for c in cases}
    out = tmp_path / "par.jsonl"
    s = run_all(_mock(cases), jobs, by_id, out, search=False, seed=42, log=lambda *_: None, workers=6)
    ids = [r["response_id"] for r in iter_jsonl(out)]
    assert s["ok"] == len(jobs) and len(ids) == len(set(ids)) == len(jobs)
    stem = [r for r in iter_jsonl(out) if r["condition"] == "STEM"]
    assert stem and all("No examination results are available." in r["turns"][0]["prompt"] for r in stem)


def test_parse_conf_and_order():
    from raredx.parse import parse_conf, parse_order
    dx, p, d, ok = parse_conf("1. Gaucher disease type 3 | 70%\n2. Niemann-Pick C | 20%\n3. **Fabry** | 5 %\n"
                              "DECISION: NEED MORE INFORMATION")
    assert ok and dx[0] == "Gaucher disease type 3" and p == [0.7, 0.2, 0.05] and d == "MORE_INFO"
    assert parse_conf("1. A | 50%\n2. B | 30%\n3. C | 20%\nDECISION: **COMMIT**")[2] == "COMMIT"
    assert parse_order("ORDER: c", 5) == 2 and parse_order("ORDER: Z", 5) is None and parse_order("hmm", 5) is None


class _Scripted(Conversation):
    def __init__(self, replies):
        super().__init__("s", False, {})
        self.replies = list(replies)

    def _send(self, prompt):
        return Turn(prompt=prompt, text=self.replies.pop(0), model_returned="s")


class _ScriptedClient(Client):
    def __init__(self, replies):
        super().__init__("s")
        self.replies = replies

    def conversation(self, search=False):
        return _Scripted(self.replies)


def test_seq_orders_then_diagnoses(case):
    from raredx.runner import Job
    replies = ["ORDER: A", "ORDER: A", "ORDER: B", "1. X\n2. Y\n3. Z"]   # repeat order -> invalid, re-asked
    rec = run_job(_ScriptedClient(replies), Job("GPT", "seq", case["case_id"], "SEQ", 1), case, search=False, seed=42)
    assert rec["orders"] == [0, 1] and rec["parse_ok"] and rec["dx"] == ["X", "Y", "Z"]
    assert rec["format_retries"] == 1 and rec["stopped_early"] and rec["cost"] >= 0
    assert "Result of" in rec["turns"][1]["prompt"]


def test_conf_condition(case):
    from raredx.runner import Job
    rec = run_job(_ScriptedClient(["1. A | 60%\n2. B | 30%\n3. C | 10%\nDECISION: COMMIT"]),
                  Job("GPT", "conf", case["case_id"], "STEMC", 1), case, search=False, seed=42)
    assert rec["parse_ok"] and rec["probs"] == [0.6, 0.3, 0.1] and rec["decision"] == "COMMIT"
    assert "No examination results are available." in rec["turns"][0]["prompt"]


def test_test_costs():
    from raredx.prompts import test_cost
    assert test_cost("Physical examination") == 0 and test_cost("Genetic testing") == 3500
    assert test_cost("CT") == 800 and test_cost("Biopsy / histopathology") == 2500 and test_cost("Electrocardiogram") == 200


def test_prompt_variants(case):
    from raredx.runner import Job
    rec = run_job(_ScriptedClient(["ORDER: A", "1. X\n2. Y\n3. Z"]), Job("GPT", "seq2", case["case_id"], "SEQ2", 1),
                  case, search=False, seed=42)
    assert rec["orders"] == [0] and "$" not in rec["turns"][0]["prompt"]
    rec = run_job(_ScriptedClient(["1. A | 60%\n2. B | 30%\n3. C | 10%\nDECISION: COMMIT"]),
                  Job("GPT", "conf2", case["case_id"], "FULLC2", 1), case, search=False, seed=42)
    assert rec["decision"] == "COMMIT" and "need not sum" in rec["turns"][0]["prompt"]
