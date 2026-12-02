"""End-to-end on mock data: run -> OE ingest -> score -> analysis tables. Guards the glue code."""
import numpy as np

from conftest import make_case
from raredx import analysis as A
from raredx.clients.mock import MockClient
from raredx.io import iter_jsonl
from raredx.runner import build_jobs, run_all
from raredx.scoring.match import auto_match, pair_key


def test_pipeline_end_to_end(tmp_path):
    cases = [make_case(f"RD-{i:03d}", n_menu=6, gold=f"Disease{i} syndrome", keys=(5,)) for i in range(1, 21)]
    by_id = {c["case_id"]: c for c in cases}
    recs = []
    for sysname, acc in (("GPT", 0.3), ("Claude", 0.6), ("OpenEvidence", 0.9)):
        client = MockClient(f"mock-{sysname}", {"accuracy": acc, "seed": 1, "gold": {c["case_id"]: c["gold"] for c in cases}})
        out = tmp_path / f"{sysname}.jsonl"
        run_all(client, build_jobs(sysname, cases, ["FULL", "SEL", "RAND"], 2), by_id, out, search=False, seed=42,
                log=lambda *_: None)
        recs += list(iter_jsonl(out))
    assert len(recs) == 3 * 20 * 3 * 2

    entries = {}
    for r in recs:
        for d in r["dx"]:
            c = by_id[r["case_id"]]
            entries.setdefault(pair_key(r["case_id"], d), {"auto": auto_match(d, c),
                                                           "judge": {"majority": "Miss", "unanimous": True}})
    scored, pending = A.score_records(recs, entries, cases_by_id=by_id)
    assert pending == 0
    acc = A.accuracy_table(scored, sorted(by_id), ["FULL", "SEL", "RAND"], B=300, seed=1)
    top1 = {(r["system"], r["condition"]): r["top1"] for r in acc}
    assert top1[("OpenEvidence", "FULL")] > top1[("GPT", "FULL")]
    assert all(r["top3"] == 1.0 for r in acc if r["condition"] != "SEL")  # mock always lists gold in top 3
    prim = A.primary_contrasts(scored, sorted(by_id), B=300, seed=1)
    ids = {r["id"] for r in prim}
    assert {"H1:GPT", "H1:Claude", "H3:GPT", "H2:OpenEvidence"} <= ids
    assert all(not np.isnan(r["p_holm"]) for r in prim)
    h1 = next(r for r in prim if r["id"] == "H1:GPT")
    assert h1["est"] > 0 and h1["lo"] > 0
    md = A.accuracy_markdown(acc)
    assert md.count("\n") == len(acc) + 2
