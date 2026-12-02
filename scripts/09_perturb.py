#!/usr/bin/env python
"""Build perturbed case files (DEVIATIONS #12) with the generator model (config [systems.Generator]: gpt-oss-120b, OpenAI open-weight).

  python scripts/09_perturb.py decisive          # automatic reviewer flags the decisive finding per case
  python scripts/09_perturb.py build             # reorder, para, distract, dropkey -> data/perturb/p_*.jsonl
  python scripts/09_perturb.py cf --n 40         # counterfactuals on cases all 3 models got right in FULL
  python scripts/09_perturb.py cf-sheet          # human review sheet for the counterfactuals

Resumable: each step caches per-case outputs in data/perturb/cache_*.jsonl.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from raredx import perturb as P  # noqa: E402
from raredx.clients import get_client  # noqa: E402
from raredx.config import load_config  # noqa: E402
from raredx.io import append_jsonl, iter_jsonl, write_jsonl  # noqa: E402
from raredx.study import load_cases  # noqa: E402

LOCK = threading.Lock()


def cached_map(path: Path, items: list[dict], fn, workers: int) -> dict[str, dict]:
    done = {r["case_id"]: r for r in iter_jsonl(path)}
    todo = [c for c in items if c["case_id"] not in done]

    def one(c):
        for attempt in range(3):
            try:
                r = fn(c)
                break
            except Exception as e:  # noqa: BLE001
                r = {"error": repr(e)}
        r = dict(r or {}, case_id=c["case_id"])
        with LOCK:
            append_jsonl(path, r)
            done[c["case_id"]] = r
    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(one, todo))
    print(f"  {path.name}: {len(done)} cached ({len(todo)} new)")
    return done


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["decisive", "build", "cf", "cf-sheet", "noconfirm"])
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cases-file", default=None, help="case set (default: frozen rare set)")
    ap.add_argument("--out-dir", default=None, help="caches + outputs (default data/perturb)")
    ap.add_argument("--only", default=None, help="build: comma list of outputs to write (e.g. p_dropkey)")
    a = ap.parse_args()
    cfg = load_config()
    cases = load_cases(cfg, a.cases_file)
    by_id = {c["case_id"]: c for c in cases}
    d = Path(a.out_dir) if a.out_dir else cfg.root / "data" / "perturb"
    d.mkdir(parents=True, exist_ok=True)
    sc = cfg.system("Generator")
    gen = get_client(sc["provider"], sc["model"], sc)

    if a.step in ("decisive", "build"):
        dec = cached_map(d / "cache_decisive.jsonl", cases, lambda c: P.decisive_item(gen, c), a.workers)
        ok = sum(1 for r in dec.values() if r.get("ok"))
        print(f"decisive finding flagged for {ok}/{len(cases)} cases")
    only = set(a.only.split(",")) if a.only else None
    if a.step == "build" and only == {"p_dropkey"}:   # no paraphrase / red-herring generation needed
        rows = [P.drop_item(c, dec[c["case_id"]]["item"]) for c in cases
                if dec[c["case_id"]].get("ok") and len(c["menu"]) > 1]
        for r in rows:
            r["role"] = "main"
        write_jsonl(d / "p_dropkey.jsonl", rows)
        print(f"p_dropkey: {len(rows)} cases -> {d / 'p_dropkey.jsonl'}")
    elif a.step == "build":
        para = cached_map(d / "cache_para.jsonl", cases,
                          lambda c: {"case": P.paraphrase(gen, c)}, a.workers)
        rh = cached_map(d / "cache_red_herring.jsonl", cases,
                        lambda c: {"red_herring": P.red_herring(gen, c)}, a.workers)
        out = {"p_reorder": [], "p_para": [], "p_distract": [], "p_dropkey": []}
        for c in cases:
            cid = c["case_id"]
            out["p_reorder"].append(P.reorder(c, cfg.seed))
            pc = para[cid].get("case")
            if pc and pc["perturbation"].get("valid"):
                out["p_para"].append(pc)
            if rh[cid].get("red_herring"):
                out["p_distract"].append(P.add_distractors(c, rh[cid]["red_herring"], cfg.seed))
            if dec[cid].get("ok") and len(c["menu"]) > 1:
                out["p_dropkey"].append(P.drop_item(c, dec[cid]["item"]))
        for name, rows in out.items():
            for r in rows:
                r["role"] = "main"
            write_jsonl(d / f"{name}.jsonl", rows)
            print(f"{name}: {len(rows)} cases -> {d / (name + '.jsonl')}")

    if a.step == "noconfirm":
        # "hard mode": remove EVERY confirmatory finding (reviewer label) plus the decisive finding and any
        # auto-flagged oracle item; keep cases with >= 3 findings left so SEL/RAND still involve a choice.
        dec = cached_map(d / "cache_decisive.jsonl", cases, lambda c: P.decisive_item(gen, c), a.workers)
        conf = cached_map(d / "cache_confirmatory.jsonl", cases, lambda c: P.confirmatory_items(gen, c), a.workers)
        rows, skipped = [], Counter()
        for c in cases:
            cid = c["case_id"]
            if not conf[cid].get("ok"):
                skipped["reviewer failed"] += 1
                continue
            rm = set(conf[cid]["items"]) | {i for i, m in enumerate(c["menu"]) if m.get("oracle")}
            if dec[cid].get("ok"):
                rm.add(dec[cid]["item"])
            if len(c["menu"]) - len(rm) < 3:
                skipped["< 3 findings left"] += 1
                continue
            r = P.drop_items(c, sorted(rm))
            r["role"] = "main"
            rows.append(r)
        write_jsonl(d / "p_noconfirm.jsonl", rows)
        n_rm = Counter(len(r["perturbation"]["removed_items"]) for r in rows)
        print(f"p_noconfirm: {len(rows)} cases kept, skipped {dict(skipped)}; findings removed per case {dict(sorted(n_rm.items()))}")

    if a.step == "cf":
        # informative only where the original is solved: all 3 models top-1 correct in FULL repeat 1 (judge verdicts)
        from raredx.io import read_json
        from raredx.scoring.match import pair_key
        from raredx.scoring.review import final_verdict
        entries = read_json(cfg.root / "results/scoring/pairs.json")
        solved = set(by_id)
        for s in ("GPT", "Gemini", "Claude"):
            ok = set()
            for r in iter_jsonl(cfg.root / f"results/raw/{s}_main.jsonl"):
                if r["condition"] == "FULL" and r["repeat"] == 1 and r["dx"]:
                    e = entries.get(pair_key(r["case_id"], r["dx"][0]))
                    if e and final_verdict(e, True)[0] == "Match":
                        ok.add(r["case_id"])
            solved &= ok
        pool = sorted(solved)
        random.Random(f"{cfg.seed}|cf").shuffle(pool)
        print(f"{len(pool)} cases solved by all 3 models in FULL r1; generating up to {a.n} counterfactuals")
        cands = [by_id[c] for c in pool[: int(a.n * 1.5)]]
        cf = cached_map(d / "cache_cf.jsonl", cands, lambda c: {"cf": P.counterfactual(gen, c)}, a.workers)
        built = [r["cf"] for r in cf.values() if r.get("cf")]
        chk = cached_map(d / "cache_cf_check.jsonl", [{"case_id": c["case_id"], **c} for c in built],
                         lambda c: P.check_counterfactual(gen, c), a.workers)
        keep = []
        for c in built:
            c["perturbation"].update(chk.get(c["case_id"], {}))
            if c["perturbation"].get("auto_ok"):
                keep.append(c)
        keep = sorted(keep, key=lambda c: pool.index(c["orig_case_id"]))[: a.n]
        for c in keep:
            c["role"] = "main"
        write_jsonl(d / "p_cf.jsonl", keep)
        print(f"counterfactuals: {len(built)} generated, {len(keep)} passed the automatic check -> p_cf.jsonl")

    if a.step == "cf-sheet":
        rows = list(iter_jsonl(d / "p_cf.jsonl"))
        path = d / "cf_review.csv"
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["cf_id", "original_dx", "new_dx", "edited_findings", "rationale", "auto_comment",
                        "valid (1/0)", "reviewer", "notes"])
            for c in rows:
                orig = by_id[c["orig_case_id"]]
                edits = " | ".join(f"[{orig['menu'][i]['label']}] {orig['menu'][i]['text']}  -->  {c['menu'][i]['text']}"
                                   for i in c["perturbation"]["edited_items"])
                w.writerow([c["case_id"], c["orig_gold"], c["gold"], edits, c["perturbation"].get("rationale", ""),
                            c["perturbation"].get("auto_comment", ""), "", "", ""])
        print(f"{len(rows)} counterfactuals -> {path} (reviewer marks valid 1/0)")


if __name__ == "__main__":
    main()
