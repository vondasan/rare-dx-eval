import csv
import json
import re

from conftest import make_case


def _cases():
    return [make_case(f"RD-{i:03d}", n_menu=4 + i % 6, pilot=i <= 4) for i in range(1, 15)]


def test_batches_cover_design_once_and_keep_triplets(tmp_path):
    from raredx.oe_batches import batch_rows, plan_batches
    cases = _cases()
    by_id = {c["case_id"]: c for c in cases}
    plan = plan_batches(cases, [1, 2, 3], 3, 42)
    assert plan == plan_batches(cases, [1, 2, 3], 3, 42)                       # deterministic
    assert [b["tier"] for b in plan][:2] == ["pilot-r1", "pilot-r1"]          # pilot first
    assert all(by_id[c]["pilot"] for b in plan if b["tier"] == "pilot-r1" for c in b["case_ids"])
    ids = []
    for b in plan:
        rows = batch_rows(b, by_id, ["FULL", "SEL", "RAND"], 42)
        per_case = {}
        for r in rows:
            per_case.setdefault(r["case_id"], set()).add(r["condition"])
        assert all(v == {"FULL", "SEL", "RAND"} for v in per_case.values())  # complete triplets
        ids += [r["response_id"] for r in rows]
    assert len(ids) == len(set(ids)) == 14 * 3 * 3


def test_batch_prompts_match_api_and_turn2(tmp_path):
    from raredx.oe import turn2_text
    from raredx.oe_batches import batch_rows, plan_batches, turn2_options
    from raredx.prompts import rand_prompt
    from raredx.runner import rand_pair_for
    cases = _cases()
    by_id = {c["case_id"]: c for c in cases}
    for b in plan_batches(cases, [1, 2], 5, 42):
        for r in batch_rows(b, by_id, ["FULL", "SEL", "RAND"], 42):
            c = by_id[r["case_id"]]
            if r["condition"] == "RAND":   # same random pair as the API systems
                assert r["prompt_turn1"] == rand_prompt(c, rand_pair_for(c, r["repeat"], 42))
    c = cases[5]
    opts = turn2_options(c)
    n = len(c["menu"])
    assert len(opts) == n * (n - 1) // 2
    assert opts["A,C"] == turn2_text(c, ["C", "A"])


def test_batch_files_ingest(tmp_path):
    from raredx.oe import ingest_sheet
    from raredx.oe_batches import write_batches
    cases = _cases()
    by_id = {c["case_id"]: c for c in cases}
    man = write_batches(cases, tmp_path, [1], 10, ["FULL", "SEL", "RAND"], 42, "VS")
    assert (tmp_path / "manifest.csv").exists()
    html = (tmp_path / man[0]["worksheet"]).read_text()
    data = json.loads(re.search(r'<script id="data" type="application/json">(.*?)</script>', html, re.S)
                      .group(1).replace("<\\/", "</"))
    assert len(data["rows"]) == man[0]["n_conversations"]
    path = tmp_path / man[0]["csv"]
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    for r in rows:
        r["raw_response"] = "1. Gaucher disease type 3\n2. Fabry disease\n3. Lymphoma"
        if r["condition"] == "SEL":
            r["choices"] = "A, B"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    recs, problems = ingest_sheet(path, by_id)
    assert not problems and len(recs) == len(rows) and all(r["parse_ok"] for r in recs)
