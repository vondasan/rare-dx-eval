"""Screen, stratify-sample and freeze the case set.

Pipeline:  raw MedR-Bench -> parse -> screen (reasons logged) -> pin pilot cases
-> stratified sample (<= max_per_disease, ~target_per_system) -> draft
-> human curation (menu_review.csv) -> freeze (cases_v1.json + sha256).
"""
from __future__ import annotations

import random
import re
from collections import Counter, defaultdict

from .medr import gold_label, parse_case_summary, primary_system, title
from .menu import DIAGNOSTIC_STATEMENT, GENERIC, build_menu, label_phrases, norm, stem_leaks


def leak_severity(phrases_hit: list[str]) -> str | None:
    """'hard' = a real disease phrase in the stem; 'soft' = only a short abbreviation."""
    if not phrases_hit:
        return None
    for p in phrases_hit:
        toks = [t for t in p.split() if t not in GENERIC]
        if len(toks) >= 2 or any(len(t) >= 6 for t in toks):
            return "hard"
    return "soft"


def disease_key(record: dict) -> str:
    names = record.get("checked_rare_disease") or []
    base = names[0] if names else gold_label(record)
    return norm(re.sub(r"\([^)]*\)", " ", base))


def screen_record(pmcid: str, record: dict, cfg_screen: dict) -> dict:
    """Return a draft case dict with `exclude_reasons` (empty list = eligible)."""
    parsed = parse_case_summary(pmcid, record["generate_case"]["case_summary"])
    gold = gold_label(record)
    phrases = label_phrases(gold, record.get("checked_rare_disease"))
    menu = build_menu(parsed, phrases)
    reasons: list[str] = []
    if not record.get("checked_rare_disease"):
        reasons.append("not_rare")
    if cfg_screen.get("drop_multi_case_reports", True) and parsed.multi_case:
        reasons.append("multi_case_report")
    if any(p.startswith("missing:") and "Chief Complaint" in p or p == "missing:ancillary" for p in parsed.problems):
        reasons.append("unparseable")
    leaks = stem_leaks(parsed.stem_text(), phrases)
    sev = leak_severity(leaks)
    if sev == "hard":
        reasons.append("answer_in_stem")
    if DIAGNOSTIC_STATEMENT.search(parsed.stem_text()) and re.search(r"(?i)\bdiagnosed with\b", parsed.stem_text()):
        reasons.append("diagnosis_statement_in_stem")
    if len(menu) < cfg_screen["min_findings"]:
        reasons.append(f"menu_lt_{cfg_screen['min_findings']}")
    if len(gold.split()) > 25 or re.search(r"(?i)\b(unknown|undetermined|unclear|possible|probable|suspected)\b", gold):
        reasons.append("vague_or_uncertain_label")
    return {
        "pmcid": pmcid,
        "title": title(record),
        "receive_time": record.get("receive_time"),
        "system": primary_system(record),
        "all_systems": record.get("body_category") or [],
        "disorder_category": record.get("disorder_category") or [],
        "disease_key": disease_key(record),
        "gold": gold,
        "orphanet_names": record.get("checked_rare_disease") or [],
        "synonyms": [],
        "label_phrases": phrases,
        "stem": parsed.stem,
        "menu": [m.to_dict() for m in menu],
        "stem_leak_phrases": leaks,
        "stem_leak_severity": sev,
        "parse_problems": parsed.problems,
        "exclude_reasons": reasons,
    }


def stratified_sample(eligible: list[dict], pinned: list[dict], n_total: int, max_per_disease: int,
                      seed: int) -> list[dict]:
    """Fill quotas per organ system around pinned (pilot) cases.

    Quota = n_total / n_systems, distributed round-robin over systems in a seeded
    random order so that the remainder does not always favour the same systems.
    """
    rng = random.Random(seed)
    chosen = list(pinned)
    per_disease = Counter(c["disease_key"] for c in chosen)
    per_system = Counter(c["system"] for c in chosen)
    pinned_ids = {c["pmcid"] for c in chosen}

    pools: dict[str, list[dict]] = defaultdict(list)
    for c in sorted(eligible, key=lambda c: c["pmcid"]):
        if c["pmcid"] not in pinned_ids:
            pools[c["system"]].append(c)
    for pool in pools.values():
        rng.shuffle(pool)

    systems = sorted(set(pools) | set(per_system))
    base = n_total // len(systems)

    def take(s: str) -> bool:
        while pools[s]:
            cand = pools[s].pop()
            if per_disease[cand["disease_key"]] < max_per_disease:
                chosen.append(cand)
                per_disease[cand["disease_key"]] += 1
                per_system[s] += 1
                return True
        return False

    # Pass 1: fill each system up to the equal quota. Pass 2: systems with spare
    # eligible cases absorb the slack left by small systems (round-robin, seeded order).
    for cap in (base, n_total):
        progressed = True
        while progressed and len(chosen) < n_total:
            progressed = False
            order = systems[:]
            rng.shuffle(order)
            for s in order:
                if len(chosen) >= n_total:
                    break
                if per_system[s] < cap and take(s):
                    progressed = True
    return chosen


def assign_ids(chosen: list[dict], pinned_ids: dict[str, str], n_ids: int) -> list[dict]:
    """Pilot cases keep their RD-ids; the rest take the free ids in (system, pmcid) order."""
    used = set(pinned_ids.values())
    free = [f"RD-{i:03d}" for i in range(1, n_ids + 1) if f"RD-{i:03d}" not in used]
    rest = sorted((c for c in chosen if c["pmcid"] not in pinned_ids), key=lambda c: (c["system"], c["pmcid"]))
    if len(rest) > len(free):
        raise ValueError("not enough free ids")
    for c in chosen:
        if c["pmcid"] in pinned_ids:
            c["case_id"] = pinned_ids[c["pmcid"]]
    for c, cid in zip(rest, free):
        c["case_id"] = cid
    return sorted(chosen, key=lambda c: c["case_id"])
