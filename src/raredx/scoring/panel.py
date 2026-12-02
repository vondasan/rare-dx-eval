"""Judge-panel diagnostics: inter-judge agreement and self-preference.

Each judge family is also a contestant, so we check whether a judge is more lenient on
answers produced by its own family than the rest of the panel is on those same answers
(Panickssery et al. 2024; Zheng et al. 2023 report LLM self-preference). The comparison
is within-pair: for every pair the system produced, judge J's Match vote is compared with
the other judges' Match votes on that same pair, so differences in answer quality between
systems cancel out.
"""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations

from ..stats import cohen_kappa
from .match import pair_key


def _votes(entries: dict) -> dict[str, dict]:
    return {k: (e.get("judge") or {}).get("votes") or {} for k, e in entries.items()}


def pairwise_agreement(entries: dict) -> list[dict]:
    votes = _votes(entries)
    judges = sorted({j for v in votes.values() for j in v if v[j]})
    rows = []
    for a, b in combinations(judges, 2):
        both = [(v[a], v[b]) for v in votes.values() if v.get(a) and v.get(b)]
        if not both:
            continue
        x, y = zip(*both)
        rows.append({"judge_a": a, "judge_b": b, "n": len(both),
                     "agreement": sum(p == q for p, q in both) / len(both),
                     "kappa": cohen_kappa(list(x), list(y)) if len(set(x) | set(y)) > 1 else 1.0})
    return rows


def leniency(entries: dict) -> dict[str, float]:
    """Share of 'Match' votes per judge over pairs every judge voted on."""
    votes = _votes(entries)
    judges = sorted({j for v in votes.values() for j in v if v[j]})
    full = [v for v in votes.values() if all(v.get(j) for j in judges)]
    return {j: sum(v[j] == "Match" for v in full) / len(full) for j in judges} if full else {}


def self_preference(entries: dict, records: list[dict], family_of: dict[str, str] | None = None) -> list[dict]:
    """Per judge: Match rate on its own family's answers vs the other judges' Match rate on the same pairs.

    family_of maps system name -> judge name (default: identity, e.g. "Claude" judges "Claude").
    Only pairs where the judge and at least one other judge voted are used.
    """
    family_of = family_of or {}
    produced_by: dict[str, set] = defaultdict(set)
    for r in records:
        for d in (r.get("dx") or [])[:3]:
            produced_by[pair_key(r["case_id"], d)].add(family_of.get(r["system"], r["system"]))
    votes = _votes(entries)
    rows = []
    for judge in sorted({j for v in votes.values() for j in v if v[j]}):
        own, others = [], []
        for k, v in votes.items():
            if judge not in produced_by.get(k, ()) or not v.get(judge):
                continue
            rest = [v[o] for o in v if o != judge and v[o]]
            if not rest:
                continue
            own.append(v[judge] == "Match")
            others.append(sum(x == "Match" for x in rest) / len(rest))
        if own:
            rows.append({"judge": judge, "n_own_pairs": len(own),
                         "match_rate_by_self": sum(own) / len(own),
                         "match_rate_by_others": sum(others) / len(others),
                         "self_minus_others": (sum(own) - sum(others)) / len(own)})
    return rows


def panel_markdown(entries: dict, records: list[dict]) -> str:
    lines = ["# Judge panel diagnostics", "", "## Pairwise agreement", "",
             "| Judges | n | Agreement | Cohen κ |", "|---|---|---|---|"]
    for r in pairwise_agreement(entries):
        lines.append(f"| {r['judge_a']} vs {r['judge_b']} | {r['n']} | {r['agreement']:.1%} | {r['kappa']:.2f} |")
    lines += ["", "## Leniency (share of Match votes, pairs all judges rated)", "",
              "| Judge | Match share |", "|---|---|"]
    lines += [f"| {j} | {s:.1%} |" for j, s in leniency(entries).items()]
    lines += ["", "## Self-preference (judge's Match rate on its own family's answers vs the other judges on the same pairs)",
              "", "| Judge | Own-family pairs | Match by self | Match by others | Self − others |", "|---|---|---|---|---|"]
    for r in self_preference(entries, records):
        lines.append(f"| {r['judge']} | {r['n_own_pairs']} | {r['match_rate_by_self']:.1%} | "
                     f"{r['match_rate_by_others']:.1%} | {r['self_minus_others']:+.1%} |")
    unan = sum(1 for e in entries.values() if (e.get("judge") or {}).get("unanimous"))
    split = sum(1 for e in entries.values() if e.get("judge") and not e["judge"].get("unanimous"))
    lines += ["", f"Unanimous pairs: {unan} · split pairs (→ human review): {split} · "
                  f"auto-matched (no judge): {sum(e.get('auto') == 'Match' for e in entries.values())}", ""]
    return "\n".join(lines)
