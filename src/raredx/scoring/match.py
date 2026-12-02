"""Tier-1 scoring: deterministic synonym matching.

Only *exact* normalized matches against the gold label / curated synonyms are
auto-scored as Match. Everything else goes to the LLM-judge panel (tier 2) and,
where the judges disagree or for the audit sample, to blinded humans (tier 3).
Verdicts are cached per unique (case_id, normalized dx) so repeats and systems
that give the same answer are scored identically.
"""
from __future__ import annotations

import re

from ..menu import norm

VERDICTS = ("Match", "Partial", "Miss")

_FILLER = re.compile(r"\b(?:the|a|an|of|disease|syndrome|disorder)\b")


def norm_dx(s: str) -> str:
    s = re.sub(r"\([^)]*\)", " ", s or "")
    return re.sub(r"\s+", " ", norm(s)).strip()


def loose(s: str) -> str:
    """Looser key used only to group near-identical strings for review, never to auto-score."""
    return re.sub(r"\s+", " ", _FILLER.sub(" ", norm_dx(s))).strip()


def gold_synonyms(case: dict) -> set[str]:
    names = [case["gold"], *case.get("synonyms", [])]
    out = {norm_dx(n) for n in names if n}
    for n in names:  # parenthesised abbreviations given in the gold label, e.g. "(JNA)"
        for abbr in re.findall(r"\(([A-Za-z0-9-]{3,})\)", n or ""):
            out.add(norm(abbr))
    return {s for s in out if s}


def auto_match(dx: str, case: dict) -> str | None:
    """Return 'Match' for an exact synonym hit, else None (= needs judging)."""
    if not dx:
        return "Miss"
    return "Match" if norm_dx(dx) in gold_synonyms(case) else None


def pair_key(case_id: str, dx: str) -> str:
    return f"{case_id}::{norm_dx(dx)}"
