#!/usr/bin/env python
"""Three-tier scoring of unique (case, diagnosis) pairs. State: <results>/scoring/pairs.json

  python scripts/05_score.py collect                         # gather pairs, tier-1 exact matching
  python scripts/05_score.py judge --judges GPT,Gemini,Claude  # tier-2 blinded LLM panel (resumable)
  python scripts/05_score.py panel                           # judge agreement + self-preference -> out/judge_panel.md
  python scripts/05_score.py sheets --raters R1,R2           # tier-3 blinded human sheets
  python scripts/05_score.py import results/scoring/review_R1.csv results/scoring/review_R2.csv
  python scripts/05_score.py adjudicate results/scoring/adjudicate.csv
  python scripts/05_score.py status
Add --results results/mock to work on mock data.
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from raredx.clients import get_client  # noqa: E402
from raredx.config import load_config  # noqa: E402
from raredx.io import read_json, write_json  # noqa: E402
from raredx.scoring.judge import judge_pair  # noqa: E402
from raredx.scoring.match import auto_match, pair_key  # noqa: E402
from raredx.scoring.review import (final_verdict, read_review_sheet, select_for_review,  # noqa: E402
                                   write_review_sheet)
from raredx.stats import cohen_kappa  # noqa: E402
from raredx.study import load_cases, load_results  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["collect", "judge", "autoreview", "panel", "sheets", "import", "adjudicate", "status"])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--results", default=None)
    ap.add_argument("--cases-file", default=None)
    ap.add_argument("--judges", default="GPT,Gemini,Claude")
    ap.add_argument("--raters", default="R1,R2")
    ap.add_argument("--audit-frac", type=float, default=0.15)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--sample", type=int, default=0, help="sheets: stratified human-validation sample size")
    a = ap.parse_args()

    cfg = load_config()
    rdir = Path(a.results) if a.results else cfg.root / cfg["paths"]["results"]
    state_path = rdir / "scoring" / "pairs.json"
    entries: dict = read_json(state_path) if state_path.exists() else {}
    cases = {c["case_id"]: c for c in load_cases(cfg, a.cases_file)}
    cf_path = cfg.root / "data" / "perturb" / "p_cf.jsonl"
    from raredx.io import iter_jsonl
    if cf_path.exists():   # counterfactual cases carry their own (new) gold label
        cases.update({c["case_id"]: c for c in iter_jsonl(cf_path)})
    for extra in sorted((cfg.root / "data" / "postcutoff").glob("cases_*.jsonl")):   # PC-/RS- control sets
        cases.update({c["case_id"]: c for c in iter_jsonl(extra)})
    nr_path = cfg.root / "data" / "nonrare" / "cases_nr.jsonl"   # NR- non-rare control set (DEVIATIONS #14)
    if nr_path.exists():
        cases.update({c["case_id"]: c for c in iter_jsonl(nr_path)})

    if a.cmd == "collect":
        n0 = len(entries)
        for r in load_results(rdir):
            c = cases[r["case_id"]]
            for d in (r.get("dx") or [])[:3]:
                k = pair_key(r["case_id"], d)
                if k not in entries:
                    entries[k] = {"case_id": r["case_id"], "candidate": d, "gold": c["gold"],
                                  "synonyms": c.get("synonyms", []), "auto": auto_match(d, c),
                                  "judge": None, "human": {}, "adjudicated": None}
                if c.get("orig_case_id"):   # counterfactual: also score the answer against the ORIGINAL gold
                    o = cases[c["orig_case_id"]]
                    k2 = pair_key(o["case_id"], d)
                    if k2 not in entries:
                        entries[k2] = {"case_id": o["case_id"], "candidate": d, "gold": o["gold"],
                                       "synonyms": o.get("synonyms", []), "auto": auto_match(d, o),
                                       "judge": None, "human": {}, "adjudicated": None}
        write_json(state_path, entries)
        auto = sum(e["auto"] == "Match" for e in entries.values())
        print(f"{len(entries)} unique pairs ({len(entries) - n0} new); {auto} auto-matched; "
              f"{len(entries) - auto} need judging")

    elif a.cmd == "judge":
        clients = {}
        for name in a.judges.split(","):
            if a.mock:
                clients[name] = _MockJudge()
            else:
                cfg.assert_runnable(name)
                sc = cfg.system(name)
                clients[name] = get_client(sc["provider"], sc["model"], {**sc, "effort": "low", "reasoning_effort": "low", "thinking_level": "low"})
        # pairs missing a valid vote from any requested judge (existing votes are kept, not re-billed)
        todo = [k for k, e in entries.items() if e["auto"] != "Match"
                and any(not ((e.get("judge") or {}).get("votes") or {}).get(n) for n in clients)]
        todo = todo[: a.limit] if a.limit else todo
        import threading
        import time
        from concurrent.futures import ThreadPoolExecutor
        lock, n_done = threading.Lock(), [0]

        def one(k):
            e = entries[k]
            for attempt in range(4):   # network/DNS errors are retried; a pair is never half-written
                try:
                    res = judge_pair(clients, e["gold"], e["synonyms"], e["candidate"], existing=e.get("judge"))
                    break
                except Exception as ex:  # noqa: BLE001
                    if attempt == 3:
                        print(f"  judge FAILED {k}: {ex!r}")
                        return
                    time.sleep(2 ** attempt * 2)
            with lock:
                e["judge"] = res
                n_done[0] += 1
                if n_done[0] % 100 == 0 or n_done[0] == len(todo):
                    write_json(state_path, entries)
                    print(f"  judged {n_done[0]}/{len(todo)}")
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            list(ex.map(one, todo))
        write_json(state_path, entries)

    elif a.cmd == "autoreview":
        # automatic reviewer (config [systems.Generator]: gpt-oss-120b, an OpenAI open-weight model, so NOT independent of GPT) breaks
        # three-way judge splits; 2-1 splits keep the panel majority. Humans audit a sample (sheets --sample).
        sc = cfg.system("Generator")
        rev = get_client(sc["provider"], sc["model"], sc)
        todo = [k for k, e in entries.items() if e.get("judge") and not e["judge"].get("majority")
                and not e.get("auto_review")]
        from raredx.scoring.judge import build_judge_prompt, parse_verdict
        for k in todo:
            e = entries[k]
            e["auto_review"] = parse_verdict(rev.conversation().send(
                build_judge_prompt(e["gold"], e["synonyms"], e["candidate"])).text)
        write_json(state_path, entries)
        print(f"automatic reviewer resolved {len(todo)} three-way splits")

    elif a.cmd == "panel":
        from raredx.scoring.panel import panel_markdown
        md = panel_markdown(entries, load_results(rdir))
        out = rdir / "out" / "judge_panel.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(md, encoding="utf-8")
        print(md)
        print(f"-> {out}")

    elif a.cmd == "sheets" and a.sample:
        # stratified validation sample for humans: half split-panel pairs, half unanimous (blinded, shuffled)
        import random as _r
        rng = _r.Random(f"{cfg.seed}|human-sample")
        split = sorted(k for k, e in entries.items() if e.get("judge") and not e["judge"].get("unanimous"))
        unan = sorted(k for k, e in entries.items() if e.get("judge") and e["judge"].get("unanimous"))
        keys = rng.sample(split, min(len(split), a.sample // 2)) + rng.sample(unan, min(len(unan), a.sample - a.sample // 2))
        for k in keys:
            entries[k]["human_sample"] = True
        rng.shuffle(keys)
        for rater in a.raters.split(","):
            write_review_sheet(rdir / "scoring" / f"sample_{rater}.csv", keys, entries, rater)
        write_json(state_path, entries)
        print(f"{len(keys)} pairs ({len(split)} split / {len(unan)} unanimous in pool) -> sample_<rater>.csv")

    elif a.cmd == "sheets":
        keys = select_for_review(entries, a.audit_frac, cfg.seed)
        for rater in a.raters.split(","):
            write_review_sheet(rdir / "scoring" / f"review_{rater}.csv", keys, entries, rater)
        write_json(state_path, entries)
        print(f"{len(keys)} pairs -> review sheets for {a.raters} (blinded, shuffled)")

    elif a.cmd == "import":
        for f in a.files:
            rater = next(csv.DictReader(open(f, encoding="utf-8")))["rater"]
            for k, v in read_review_sheet(f).items():
                entries[k].setdefault("human", {})[rater] = v
        write_json(state_path, entries)
        _agreement_report(entries, rdir)

    elif a.cmd == "adjudicate":
        for f in a.files:
            for k, v in read_review_sheet(f).items():
                entries[k]["adjudicated"] = v
        write_json(state_path, entries)

    srcs = Counter(final_verdict(e)[1] for e in entries.values())
    print("final-verdict sources:", dict(srcs))
    if srcs.get("pending"):
        print(f"{srcs['pending']} pairs still pending -> analysis will refuse to run without --allow-pending")


def _agreement_report(entries: dict, rdir: Path) -> None:
    both = [(e, list(e["human"].values())) for e in entries.values() if len(e.get("human", {})) >= 2]
    if both:
        a = [h[0] for _, h in both]
        b = [h[1] for _, h in both]
        print(f"human-human: n={len(both)} agreement={sum(x == y for x, y in zip(a, b)) / len(both):.3f} "
              f"kappa={cohen_kappa(a, b):.3f}")
        dis = [k for k, e in entries.items() if len(set(e.get("human", {}).values())) > 1 and not e.get("adjudicated")]
        if dis:
            write_review_sheet(rdir / "scoring" / "adjudicate.csv", dis, entries, "ADJ")
            print(f"{len(dis)} disagreements -> {rdir / 'scoring' / 'adjudicate.csv'}")
    judged = [(e["judge"]["majority"], next(iter(e["human"].values()))) for e in entries.values()
              if e.get("judge") and e["judge"].get("majority") and e.get("human")]
    if judged:
        agree = sum(j == h for j, h in judged) / len(judged)
        print(f"judge-majority vs human: n={len(judged)} agreement={agree:.3f}"
              + ("  << below 0.90: send ALL judged pairs to human review (ANALYSIS_PLAN 4.3)" if agree < 0.9 else ""))
        for name in sorted({n for e in entries.values() if e.get("judge") for n in e["judge"]["votes"]}):
            pairs = [(e["judge"]["votes"][name], next(iter(e["human"].values()))) for e in entries.values()
                     if e.get("judge") and e.get("human") and e["judge"]["votes"].get(name)]
            if pairs:
                print(f"  judge {name}: agreement with human {sum(x == y for x, y in pairs) / len(pairs):.3f} (n={len(pairs)})")


class _MockJudge:
    """Offline judge for pipeline tests: Match if candidate shares the gold's first word."""
    def conversation(self, search=False):
        return self

    def send(self, prompt):
        import re
        from types import SimpleNamespace
        gold = re.search(r"Reference \(gold\) diagnosis: (.*)", prompt).group(1).lower().split()
        cand = re.search(r"Candidate diagnosis: (.*)", prompt).group(1).lower().split()
        v = "Match" if gold and cand and gold[0] == cand[0] else "Miss"
        return SimpleNamespace(text=f'{{"verdict": "{v}", "reason": "mock"}}')


if __name__ == "__main__":
    main()
