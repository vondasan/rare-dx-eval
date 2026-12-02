"""Detect whether a search-enabled system retrieved the source case report.

All cases are PMC case reports (Jul-Nov 2024). OpenEvidence always searches the
literature and the search-arm models may too, so a 'correct' answer could come
from finding the very article. We flag a response as source_retrieved when any
cited URL contains the PMC id, or any cited title is a close match to the
article title. Primary analyses are re-run excluding flagged responses.
"""
from __future__ import annotations

import difflib

from ..menu import norm


def title_similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()


def source_retrieved(citations: list[dict], pmcid: str, article_title: str, threshold: float = 0.85) -> bool:
    pmc_num = pmcid.lower().replace("pmc", "")
    for c in citations or []:
        url = (c.get("url") or "").lower()
        if pmcid.lower() in url or (pmc_num and f"pmc{pmc_num}" in url.replace("/", "")):
            return True
        t = c.get("title") or ""
        if t and article_title and title_similarity(t, article_title) >= threshold:
            return True
    return False
