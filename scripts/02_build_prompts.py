#!/usr/bin/env python
"""Freeze random pairs and all turn-1 prompts; verify pilot prompts are unchanged.

  python scripts/02_build_prompts.py            # uses data/frozen/cases_v1.json
  python scripts/02_build_prompts.py --cases data/curation/cases_draft.jsonl   # dry run on the draft
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from raredx.config import load_config  # noqa: E402
from raredx.io import sha256_text, write_json, write_jsonl  # noqa: E402
from raredx.prompts import full_prompt, rand_prompt, sel_turn1  # noqa: E402
from raredx.runner import rand_pair_for  # noqa: E402
from raredx.study import load_cases  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default=None)
    a = ap.parse_args()
    cfg = load_config()
    cases = load_cases(cfg, a.cases)
    R = cfg["study"]["repeats"]
    pairs = {c["case_id"]: {str(r): rand_pair_for(c, r, cfg.seed) for r in range(1, R + 1)} for c in cases}
    prompts = []
    for c in cases:
        for cond, fn in (("FULL", lambda c, r: full_prompt(c)), ("SEL", lambda c, r: sel_turn1(c)),
                         ("RAND", lambda c, r: rand_prompt(c, pairs[c["case_id"]][str(r)]))):
            for r in range(1, R + 1):
                p = fn(c, r)
                prompts.append({"case_id": c["case_id"], "condition": cond, "repeat": r, "prompt": p,
                                "sha256": sha256_text(p)})
    write_json(cfg.path("random_pairs"), pairs)
    write_jsonl(cfg.path("prompts"), prompts)
    print(f"{len(cases)} cases -> {len(prompts)} turn-1 prompts -> {cfg.path('prompts')}")

    # Pilot integrity: regenerated prompts must equal the legacy OpenEvidence sheet byte for byte.
    legacy = {(r["case_id"], r["condition"]): r["prompt_turn1"]
              for r in csv.DictReader(open(cfg.path("legacy_pilot_csv"), encoding="utf-8"))}
    ours = {(p["case_id"], p["condition"]): p["prompt"] for p in prompts if p["repeat"] == 1}
    checked = [k for k in legacy if k in ours]
    bad = [k for k in checked if legacy[k] != ours[k]]
    print(f"pilot prompt check: {len(checked) - len(bad)}/{len(checked)} identical to legacy sheet")
    for k in bad[:10]:
        print("  MISMATCH", k)
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
