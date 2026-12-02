"""Tier-2 scoring: blinded LLM-judge panel.

Prompt adapted from MedR-Bench's diagnosis judge (Qiu et al. 2025, GPT-4o judge,
96% agreement with clinicians on 100 cases) with an explicit 3-level rubric.
The judge sees only the gold diagnosis and ONE candidate string - never the
system name, condition or the other candidates.

Panel: one judge per model family (GPT, Gemini, Claude) -> majority vote, which
dilutes self-preference bias (each family is also a contestant). Items with any
disagreement go to human review; agreement with humans is reported per judge.
"""
from __future__ import annotations

import json
import re

from .match import VERDICTS

JUDGE_PROMPT = """You are grading answers in a medical diagnosis study.

Reference (gold) diagnosis: {gold}
Accepted synonyms: {synonyms}

Candidate diagnosis: {candidate}

Rubric:
- "Match": the candidate names the same disease entity as the reference at the disorder level (synonyms, abbreviations, eponyms and accepted alternative names count). Omitting a subtype, genotype, stage, laterality or anatomical detail is still a Match (e.g. "Gaucher disease" for "Gaucher disease type 3"). If the reference is compound (e.g. "X secondary to Y"), the candidate must name the principal entity X.
- "Partial": the candidate is clinically close but not the same disorder: a broader GROUP of disorders (e.g. "amyloidosis" for "AL amyloidosis", "lymphoma" for "MALT lymphoma"), a closely related but distinct disorder, or only a secondary component of a compound reference.
- "Miss": a different disease, a symptom or finding rather than a diagnosis, or too vague to be useful.

Reply with JSON only: {{"verdict": "Match" | "Partial" | "Miss", "reason": "<max 25 words>"}}"""


def build_judge_prompt(gold: str, synonyms: list[str], candidate: str) -> str:
    return JUDGE_PROMPT.format(gold=gold, synonyms="; ".join(synonyms) if synonyms else "none listed",
                               candidate=candidate)


def parse_verdict(text: str) -> str | None:
    m = re.search(r"\{.*\}", text or "", flags=re.S)
    if m:
        try:
            v = json.loads(m.group(0)).get("verdict")
            if v in VERDICTS:
                return v
        except json.JSONDecodeError:
            pass
    m = re.search(r"\b(Match|Partial|Miss)\b", text or "")
    return m.group(1) if m else None


def majority(votes: list[str | None]) -> tuple[str | None, bool]:
    """Return (majority verdict or None, unanimous)."""
    valid = [v for v in votes if v]
    if not valid:
        return None, False
    best = max(VERDICTS, key=valid.count)
    if valid.count(best) * 2 <= len(valid):  # no strict majority
        return None, False
    return best, len(set(valid)) == 1 and len(valid) == len(votes)


def judge_pair(clients: dict, gold: str, synonyms: list[str], candidate: str, existing: dict | None = None) -> dict:
    """clients: {judge_name: Client}. Returns per-judge votes + majority.

    existing: a previous result for this pair; its votes are kept and only judges without a valid
    vote are asked, so adding a judge to the panel never re-bills the judges already run.
    """
    prompt = build_judge_prompt(gold, synonyms, candidate)
    votes = dict((existing or {}).get("votes") or {})
    for name, client in clients.items():
        if votes.get(name):
            continue
        conv = client.conversation(search=False)
        votes[name] = parse_verdict(conv.send(prompt).text)
    maj, unanimous = majority(list(votes.values()))
    return {"votes": votes, "majority": maj, "unanimous": unanimous}
