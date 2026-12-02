"""Turn scored records into the pre-specified tables (docs/ANALYSIS_PLAN.md)."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .scoring.leakage import source_retrieved
from .scoring.match import pair_key
from .scoring.review import final_verdict
from .stats import boot_ci, case_means, diff, diff_in_diff, holm, key_hit_lift, mean, repeat_consistency

GENERAL = ["GPT", "Gemini", "Claude"]
SPECIALIST = "OpenEvidence"


def score_records(records: list[dict], entries: dict[str, dict], partial_as_match: bool = False,
                  cases_by_id: dict | None = None, provisional_majority: bool = False) -> tuple[list[dict], int]:
    """Attach top1/top3 (0/1) to each record. Returns (scored, n_pending_pairs)."""
    ok_set = {"Match", "Partial"} if partial_as_match else {"Match"}
    pending = 0
    out = []
    for r in records:
        verdicts = []
        for d in (r.get("dx") or [])[:3]:
            e = entries.get(pair_key(r["case_id"], d))
            v, _ = final_verdict(e, provisional_majority) if e else (None, "missing")
            if v is None:
                pending += 1
            verdicts.append(v)
        s = dict(r)
        s["verdicts"] = verdicts
        s["top1"] = int(bool(verdicts) and verdicts[0] in ok_set)
        s["top3"] = int(any(v in ok_set for v in verdicts))
        if cases_by_id is not None:
            c = cases_by_id[r["case_id"]]
            s["source_retrieved"] = source_retrieved(r.get("citations", []), c["pmcid"], c.get("title", ""))
        out.append(s)
    return out, pending


def systems_present(records: list[dict], arm: str = "main") -> list[str]:
    order = GENERAL + [SPECIALIST]
    present = {r["system"] for r in records if r.get("arm", "main") == arm}
    return [s for s in order if s in present] + sorted(present - set(order))


def accuracy_table(scored, case_ids, conditions, B, seed, arm="main") -> list[dict]:
    rows = []
    for sys_ in systems_present(scored, arm):
        for cond in conditions:
            row = {"system": sys_, "arm": arm, "condition": cond}
            for metric in ("top1", "top3"):
                ci = boot_ci(mean, [case_means(scored, sys_, cond, metric, case_ids, arm)], B=B, seed=seed)
                row.update({metric: ci["est"], f"{metric}_lo": ci["lo"], f"{metric}_hi": ci["hi"], "n_cases": ci["n"]})
            rows.append(row)
    return rows


def primary_contrasts(scored, case_ids, B, seed) -> list[dict]:
    cm = lambda s, c, m="top1": case_means(scored, s, c, m, case_ids)  # noqa: E731
    present = systems_present(scored)
    rows = []
    for s in present:   # H2: selection gain per system
        r = boot_ci(diff, [cm(s, "SEL"), cm(s, "RAND")], B=B, seed=seed)
        rows.append({"id": f"H2:{s}", "contrast": f"Selection gain {s} (SEL-RAND, top-1)", **r})
    if SPECIALIST in present:
        for g in [x for x in GENERAL if x in present]:
            r = boot_ci(diff, [cm(SPECIALIST, "FULL"), cm(g, "FULL")], B=B, seed=seed)
            rows.append({"id": f"H1:{g}", "contrast": f"Top-1 FULL: OpenEvidence - {g}", **r})
            r = boot_ci(diff_in_diff, [cm(SPECIALIST, "SEL"), cm(SPECIALIST, "RAND"), cm(g, "SEL"), cm(g, "RAND")],
                        B=B, seed=seed)
            rows.append({"id": f"H3:{g}", "contrast": f"Selection-gain difference: OpenEvidence - {g}", **r})
    adj = holm({r["id"]: r["p"] for r in rows if not np.isnan(r["p"])})
    for r in rows:
        r["p_holm"] = adj.get(r["id"], np.nan)
    return rows


def search_contrasts(scored, case_ids, B, seed) -> list[dict]:
    """Search-parity arm: effect of search per general model, and OE vs search-ON general models."""
    rows = []
    for g in GENERAL:
        for cond in ("FULL", "SEL"):
            on = case_means(scored, g, cond, "top1", case_ids, arm="search")
            if np.all(np.isnan(on)):
                continue
            off = case_means([r for r in scored if r["repeat"] == 1], g, cond, "top1", case_ids, arm="main")
            rows.append({"id": f"S:{g}:{cond}", "contrast": f"{g} {cond}: search ON - OFF (repeat 1)",
                         **boot_ci(diff, [on, off], B=B, seed=seed)})
            oe = case_means(scored, SPECIALIST, cond, "top1", case_ids)
            if not np.all(np.isnan(oe)):
                rows.append({"id": f"P:{g}:{cond}", "contrast": f"{cond}: OpenEvidence - {g} with search",
                             **boot_ci(diff, [oe, on], B=B, seed=seed)})
    return rows


def process_table(scored) -> list[dict]:
    rows = []
    for (s, arm) in sorted({(r["system"], r.get("arm", "main")) for r in scored}):
        rs = [r for r in scored if r["system"] == s and r.get("arm", "main") == arm]
        sel = [r for r in rs if r["condition"] == "SEL"]
        rows.append({
            "system": s, "arm": arm, "n_responses": len(rs),
            "format_retry_rate": np.mean([r["format_retries"] > 0 for r in rs]),
            "unparseable_rate": np.mean([not r["parse_ok"] for r in rs]),
            "refusal_rate": np.mean([bool(r.get("refused")) for r in rs]),
            "sel_valid_choice_rate": np.mean([bool(r.get("choices_ok")) for r in sel]) if sel else np.nan,
            "source_retrieved_rate": np.mean([bool(r.get("source_retrieved")) for r in rs]),
        })
    return rows


def selection_table(scored, cases_by_id) -> list[dict]:
    rows = []
    for s in systems_present(scored):
        sel = [r for r in scored if r["system"] == s and r["condition"] == "SEL" and r.get("arm", "main") == "main"]
        rows.append({"system": s, **key_hit_lift(sel, cases_by_id)})
    return rows


def consistency_table(scored, conditions) -> list[dict]:
    return [{"system": s, "condition": c, **repeat_consistency(scored, s, c)}
            for s in systems_present(scored) for c in conditions]


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})


def accuracy_markdown(rows: list[dict]) -> str:
    pct = lambda r, m: f"{100*r[m]:.0f}% ({100*r[m+'_lo']:.0f}-{100*r[m+'_hi']:.0f})" if not np.isnan(r[m]) else "n/a"  # noqa: E731
    out = ["| System | Arm | Condition | Top-1 (95% CI) | Top-3 (95% CI) | Cases |", "|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['system']} | {r['arm']} | {r['condition']} | {pct(r,'top1')} | {pct(r,'top3')} | {r['n_cases']} |")
    return "\n".join(out) + "\n"
