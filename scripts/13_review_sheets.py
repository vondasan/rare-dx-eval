#!/usr/bin/env python
"""Generate the remaining human-validation sheets (see docs/HUMAN_REVIEW.md).

  python scripts/13_review_sheets.py
    -> data/perturb/confirm_review.csv     40 cases: are the auto-flagged decisive/confirmatory findings right?
    -> data/postcutoff/structure_review.csv 20 post-cutoff cases: was the report structured faithfully?
(The judge sample sheets come from `05_score.py sheets --sample 200`; the counterfactual sheet from
`09_perturb.py cf-sheet`.)
"""
from __future__ import annotations

import csv
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from raredx.config import load_config  # noqa: E402
from raredx.io import iter_jsonl  # noqa: E402
from raredx.study import load_cases  # noqa: E402


def main() -> None:
    cfg = load_config()
    root = cfg.root
    cases = {c["case_id"]: c for c in load_cases(cfg)}
    dec = {r["case_id"]: r for r in iter_jsonl(root / "data/perturb/cache_decisive.jsonl")}
    conf = {r["case_id"]: r for r in iter_jsonl(root / "data/perturb/cache_confirmatory.jsonl")}
    ids = sorted(c for c in cases if dec.get(c, {}).get("ok") and conf.get(c, {}).get("ok"))
    rng = random.Random(f"{cfg.seed}|confirm-review")
    sample = sorted(rng.sample(ids, 40))
    path = root / "data/perturb/confirm_review.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "gold_diagnosis", "item", "finding_label", "finding_text", "auto_decisive", "auto_confirmatory",
                    "human_confirmatory (1/0)", "human_most_decisive (mark one item 1)", "reviewer", "notes"])
        for cid in sample:
            c = cases[cid]
            for i, m in enumerate(c["menu"]):
                w.writerow([cid if i == 0 else "", c["gold"] if i == 0 else "", i + 1, m["label"], m["text"],
                            int(dec[cid]["item"] == i), int(i in set(conf[cid]["items"])), "", "", "", ""])
    print(f"40 cases -> {path}")

    post = list(iter_jsonl(root / "data/postcutoff/cases_post.jsonl"))
    ft = {r["pmcid"]: r for r in iter_jsonl(root / "data/postcutoff/fulltext.jsonl")}
    rng = random.Random(f"{cfg.seed}|structure-review")
    sample = sorted(rng.sample(post, min(20, len(post))), key=lambda c: c["case_id"])
    path = root / "data/postcutoff/structure_review.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "pmcid", "article_url", "gold_diagnosis", "history (stem)", "findings",
                    "diagnosis_correct (1/0)", "facts_faithful (1/0)", "answer_leaked_in_history (1/0)",
                    "rare_disease (1/0)", "reviewer", "notes"])
        for c in sample:
            stem = " | ".join(f"{k}: {v}" for k, v in c["stem"].items() if v)
            fnd = " || ".join(f"{m['label']}: {m['text']}" for m in c["menu"])
            w.writerow([c["case_id"], c["pmcid"], f"https://europepmc.org/article/PMC/{c['pmcid']}", c["gold"], stem, fnd,
                        "", "", "", "", "", ""])
    print(f"{len(sample)} cases -> {path}")


if __name__ == "__main__":
    main()
