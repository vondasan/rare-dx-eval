"""Recover the 30 pilot cases from the legacy OpenEvidence sheet.

The original pipeline (week1/: cases_v1.json, run_api.py, ...) was lost. The
legacy CSV still holds the exact prompts, so we recover each pilot case's stem,
menu (labels + result texts) and repeat-1 random pair, and match it back to its
MedR-Bench PMC id. Pilot cases are pinned into the new frozen set verbatim so
that prompts already distributed to collectors stay valid.
"""
from __future__ import annotations

import csv
import difflib
import re

from .menu import norm

_FINDINGS_HDR = "FINDINGS:"
_RAND_HDR = "Two examination results are available:"
_ANSWER = "\n\nAnswer in exactly this format"


def _between(text: str, start: str, end: str) -> str:
    i = text.index(start) + len(start)
    j = text.index(end, i)
    return text[i:j].strip("\n")


def _stem_lines(prompt: str, end_marker: str) -> dict[str, str]:
    block = _between(prompt, "CASE:\n", end_marker)
    stem = {}
    for line in block.split("\n"):
        if ": " in line:
            k, v = line.split(": ", 1)
            stem[k.strip()] = v.strip()
    return stem


def _menu_lines(block: str, labels: list[str]) -> list[tuple[str, str]]:
    """Split 'Label: text' lines using the known SEL labels (texts may contain ': ')."""
    out = []
    for line in block.split("\n"):
        line = line.strip()
        if not line:
            continue
        for lab in sorted(labels, key=len, reverse=True):
            if line.startswith(lab + ": "):
                out.append((lab, line[len(lab) + 2:].strip()))
                break
        else:
            raise ValueError(f"menu line does not start with a known label: {line[:80]!r}")
    return out


def parse_legacy_sheet(path) -> dict[str, dict]:
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    by_case: dict[str, dict[str, dict]] = {}
    for r in rows:
        by_case.setdefault(r["case_id"], {})[r["condition"]] = r
    cases = {}
    for cid, conds in sorted(by_case.items()):
        sel = conds["SEL"]["prompt_turn1"]
        menu_block = _between(sel, "AVAILABLE FINDINGS:\n", "\n\nAnswer in exactly this format")
        labels = [re.sub(r"^[A-Z]\.\s+", "", l.strip()) for l in menu_block.split("\n") if l.strip()]
        full = conds["FULL"]["prompt_turn1"]
        stem = _stem_lines(full, _FINDINGS_HDR)
        menu = _menu_lines(_between(full, _FINDINGS_HDR + "\n", _ANSWER), labels)
        if [m[0] for m in menu] != labels:
            raise ValueError(f"{cid}: FULL findings order != SEL menu order")
        rand_block = _between(conds["RAND"]["prompt_turn1"], _RAND_HDR + "\n", _ANSWER)
        rand_labels = [lab for lab, _ in _menu_lines(rand_block, labels)]
        cases[cid] = {"case_id": cid, "stem": stem, "menu": [{"label": l, "text": t} for l, t in menu],
                      "rand_pair_r1": [labels.index(l) for l in rand_labels]}
    return cases


def match_to_medr(pilot: dict[str, dict], parsed_stems: dict[str, str]) -> dict[str, dict]:
    """Match each pilot case to the MedR-Bench record with the most similar stem text."""
    keys = list(parsed_stems)
    normed = {k: norm(v) for k, v in parsed_stems.items()}
    out = {}
    for cid, case in pilot.items():
        target = norm("\n".join(f"{k}: {v}" for k, v in case["stem"].items()))
        cc = norm(case["stem"].get("Chief Complaint", ""))[:60]
        cands = [k for k in keys if cc and cc in normed[k]] or keys
        scored = sorted(((difflib.SequenceMatcher(None, target, normed[k]).ratio(), k) for k in cands), reverse=True)
        best, second = scored[0], (scored[1] if len(scored) > 1 else (0.0, None))
        out[cid] = {"pmcid": best[1], "similarity": round(best[0], 3),
                    "runner_up": second[1], "runner_up_similarity": round(second[0], 3)}
    return out
