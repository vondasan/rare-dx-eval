"""Parse model answers: ranked diagnosis lists and CHOICES lines."""
from __future__ import annotations

import re

_NUM_LINE = re.compile(r"^\s*(?:\*\*)?\s*([1-9])\s*[.)\]:-]\s*(.+?)\s*$")
_CITATION = re.compile(r"\s*\[(?:\d+(?:[,–-]\s*\d+)*)\]")
_PAIR = re.compile(r"(?<![A-Za-z])\(?([A-Z])\)?\s*(?:,|and|&|/)\s*\(?([A-Z])\)?(?![A-Za-z])")
_CHOICES = re.compile(r"CHOICES?\s*[:\-]\s*\(?([A-Za-z])\)?\s*(?:,|and|&|/|\s)\s*\(?([A-Za-z])\)?", re.I)


def clean_dx(s: str) -> str:
    s = _CITATION.sub("", s)
    s = s.replace("**", "").replace("__", "").strip()
    s = re.sub(r"^<|>$", "", s).strip()
    # Drop trailing rationale: "Gaucher disease type 3 - because ..." / "(most likely)"
    s = re.split(r"\s+[–—-]\s+|\s*:\s+(?=[A-Z])", s, maxsplit=1)[0]
    s = re.sub(r"\s*\((?:most|least|less|more)? ?likely[^)]*\)\s*$", "", s, flags=re.I)
    return s.strip(" .;*")


def parse_ranked_dx(text: str, n: int = 3) -> tuple[list[str], bool]:
    """Return (diagnoses, ok). ok=True only if items 1..n were found in order.

    Long answers (e.g. OpenEvidence prose with citations) are tolerated: the
    first run of lines numbered 1..n is used.
    """
    found: dict[int, str] = {}
    for line in (text or "").splitlines():
        m = _NUM_LINE.match(line)
        if not m:
            continue
        k, body = int(m.group(1)), clean_dx(m.group(2))
        if k == 1 and found:  # a second numbered list started; keep the first complete one
            if all(i in found for i in range(1, n + 1)):
                break
            found = {}
        if 1 <= k <= n and k not in found and body:
            found[k] = body
    dx = [found[i] for i in range(1, n + 1) if i in found]
    return dx, len(dx) == n and all(i in found for i in range(1, n + 1))


def parse_choices(text: str, n_menu: int) -> tuple[list[int], bool]:
    """Return (sorted 0-based indices, ok). ok requires two distinct valid letters."""
    m = _CHOICES.search(text or "")
    letters: list[str] = []
    if m:
        letters = [m.group(1).upper(), m.group(2).upper()]
    else:  # fallback: an explicit letter pair such as "C, F" / "C and F" / "(C) & (F)"
        m2 = _PAIR.search(text or "")
        if m2:
            letters = [m2.group(1), m2.group(2)]
    idx = [ord(c) - 65 for c in letters]
    ok = len(idx) == 2 and idx[0] != idx[1] and all(0 <= i < n_menu for i in idx)
    return (sorted(idx) if ok else []), ok


_CONF_LINE = re.compile(r"^\s*(?:\*\*)?\s*([1-9])\s*[.)\]:-]\s*(.+?)\s*[|│]\s*(\d{1,3}(?:\.\d+)?)\s*%?\s*(?:\*\*)?\s*$")
_DECISION = re.compile(r"DECISION\s*[:\-]\s*\**\s*(COMMIT|NEED\s+MORE\s+INFORMATION)", re.I)
_ORDER = re.compile(r"ORDER\s*[:\-]\s*\**\s*\(?([A-Za-z])\)?(?![A-Za-z])", re.I)


def parse_conf(text: str, n: int = 3) -> tuple[list[str], list[float], str | None, bool]:
    """'1. dx | 60%' lines + 'DECISION: COMMIT|NEED MORE INFORMATION' -> (dx, probs 0-1, decision, ok)."""
    found: dict[int, tuple[str, float]] = {}
    for line in (text or "").splitlines():
        m = _CONF_LINE.match(line)
        if m and 1 <= int(m.group(1)) <= n and int(m.group(1)) not in found:
            found[int(m.group(1))] = (clean_dx(m.group(2)), min(100.0, float(m.group(3))) / 100)
    md = _DECISION.search(text or "")
    decision = None if not md else ("COMMIT" if md.group(1).upper().startswith("COMMIT") else "MORE_INFO")
    dx = [found[i][0] for i in range(1, n + 1) if i in found]
    probs = [found[i][1] for i in range(1, n + 1) if i in found]
    ok = len(dx) == n and decision is not None
    return dx, probs, decision, ok


def parse_order(text: str, n_menu: int) -> int | None:
    m = _ORDER.search(text or "")
    if not m:
        return None
    i = ord(m.group(1).upper()) - 65
    return i if 0 <= i < n_menu else None
