"""Tier-3 scoring: blinded human review, adjudication and final verdicts.

Precedence for the final verdict of a unique (case, diagnosis) pair:
  1. exact synonym match (tier 1)                         -> Match
  2. adjudicated human verdict, else agreeing human pair   -> human
  3. unanimous judge panel                                 -> judge verdict
  4. anything else (split panel, no majority, missing)     -> REQUIRES human review
Audit: a seeded random sample (default 15%) of unanimous-judge pairs is also sent
to two blinded humans; if judge-vs-human agreement < 0.90, ALL judged pairs go to humans.
"""
from __future__ import annotations

import csv
import random
from pathlib import Path

REVIEW_FIELDS = ["pair_key", "case_id", "gold", "synonyms", "candidate", "verdict", "rater", "notes"]


def needs_human(entry: dict) -> bool:
    if entry.get("auto") == "Match":
        return False
    j = entry.get("judge") or {}
    return not j.get("unanimous")


def select_for_review(entries: dict[str, dict], audit_frac: float, seed: int) -> list[str]:
    must = [k for k, e in entries.items() if needs_human(e)]
    unanimous = sorted(k for k, e in entries.items() if e.get("auto") != "Match" and not needs_human(e))
    rng = random.Random(f"{seed}|audit")
    audit = rng.sample(unanimous, k=round(audit_frac * len(unanimous))) if unanimous else []
    for k in audit:
        entries[k]["audit"] = True
    keys = sorted(set(must) | set(audit))
    random.Random(f"{seed}|review-order").shuffle(keys)   # blind to system / condition / order
    return keys


def write_review_sheet(path: str | Path, keys: list[str], entries: dict[str, dict], rater: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=REVIEW_FIELDS)
        w.writeheader()
        for k in keys:
            e = entries[k]
            w.writerow({"pair_key": k, "case_id": e["case_id"], "gold": e["gold"],
                        "synonyms": "; ".join(e.get("synonyms", [])), "candidate": e["candidate"],
                        "verdict": "", "rater": rater, "notes": ""})


def read_review_sheet(path: str | Path) -> dict[str, str]:
    out = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            v = (r.get("verdict") or "").strip().capitalize()
            if v in ("Match", "Partial", "Miss"):
                out[r["pair_key"]] = v
    return out


def final_verdict(entry: dict, provisional_majority: bool = False) -> tuple[str | None, str]:
    """Return (verdict, source).

    provisional_majority: for interim/pilot reporting only - a split panel with a strict majority
    returns that majority (source "judge_majority_provisional") instead of "pending".
    """
    if entry.get("auto") == "Match":
        return "Match", "auto"
    if entry.get("adjudicated"):
        return entry["adjudicated"], "adjudicated"
    h = entry.get("human") or {}
    hv = [v for v in h.values() if v]
    if len(hv) >= 2 and len(set(hv)) == 1:
        return hv[0], "human_agree"
    if len(hv) == 1 and not (entry.get("judge") or {}).get("unanimous"):
        return hv[0], "human_single"
    j = entry.get("judge") or {}
    if j.get("unanimous"):
        return j["majority"], "judge_unanimous"
    if provisional_majority and j.get("majority"):
        return j["majority"], "judge_majority_provisional"
    if provisional_majority and entry.get("auto_review"):
        return entry["auto_review"], "auto_reviewer"
    return None, "pending"
