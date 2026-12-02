#!/usr/bin/env python
"""Export a self-contained results package (CSV files + REPORT.md + figures) to <results>/report/.

Reuses the pre-specified scoring/statistics from 06_analyze.py; adds response-level and case-level
exports plus clearly labelled EXPLORATORY tables (between-system contrasts, organ-system breakdown,
evidence-choice frequencies, cost). Re-run after human review without the interim flags.

  python scripts/09_export_report.py --provisional-majority --allow-pending   # interim (before human review)
  python scripts/09_export_report.py                                          # final
"""
from __future__ import annotations

import argparse
import collections
import shutil
import sys
from datetime import date
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from raredx import analysis as A  # noqa: E402
from raredx import figures as F  # noqa: E402
from raredx.config import load_config  # noqa: E402
from raredx.io import read_json  # noqa: E402
from raredx.scoring.match import pair_key  # noqa: E402
from raredx.scoring.review import final_verdict  # noqa: E402
from raredx.stats import boot_ci, case_means, diff, holm, mean  # noqa: E402
from raredx.study import load_cases, load_results  # noqa: E402


def pct(x: float) -> str:
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.0f}%"


def pts(x: float) -> str:
    return f"{100 * x:+.1f}"


def md_table(rows: list[dict], cols: list[tuple[str, str]]) -> str:
    head = "| " + " | ".join(h for _, h in cols) + " |\n|" + "---|" * len(cols) + "\n"
    return head + "".join("| " + " | ".join(str(r[k]) for k, _ in cols) + " |\n" for r in rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=None)
    ap.add_argument("--cases-file", default=None)
    ap.add_argument("--allow-pending", action="store_true")
    ap.add_argument("--provisional-majority", action="store_true")
    ap.add_argument("--bootstrap", type=int, default=None)
    ap.add_argument("--out", default=None, help="default: <results>/report")
    a = ap.parse_args()

    cfg = load_config()
    rdir = Path(a.results) if a.results else cfg.root / cfg["paths"]["results"]
    out = Path(a.out) if a.out else rdir / "report"
    out.mkdir(parents=True, exist_ok=True)
    cases = load_cases(cfg, a.cases_file)
    by_id = {c["case_id"]: c for c in cases}
    case_ids = sorted(by_id)
    B = a.bootstrap or cfg["analysis"]["bootstrap_resamples"]
    seed, conds = cfg.seed, cfg["study"]["conditions"]
    interim = a.provisional_majority or a.allow_pending

    records = [r for r in load_results(rdir) if r["case_id"] in by_id]
    entries = read_json(rdir / "scoring" / "pairs.json")
    scored, pending = A.score_records(records, entries, cases_by_id=by_id, provisional_majority=a.provisional_majority)
    if pending and not a.allow_pending:
        sys.exit(f"{pending} diagnosis verdicts are pending. Use --allow-pending (interim) or finish scoring.")
    main_ = [r for r in scored if r.get("arm", "main") == "main"]
    systems = A.systems_present(main_)

    # ------------------------------------------------------------ 1. response-level export
    src_count = collections.Counter()
    resp_rows = []
    for r in sorted(main_, key=lambda r: (r["system"], r["case_id"], conds.index(r["condition"]), r["repeat"])):
        c = by_id[r["case_id"]]
        dx = (r.get("dx") or []) + [""] * 3
        srcs = []
        for d in (r.get("dx") or [])[:3]:
            e = entries.get(pair_key(r["case_id"], d))
            srcs.append(final_verdict(e, a.provisional_majority)[1] if e else "missing")
        src_count.update(srcs)
        verdicts = (r.get("verdicts") or []) + [""] * 3
        revealed = r.get("revealed") or []
        resp_rows.append({
            "response_id": r["response_id"], "system": r["system"], "model_returned": r.get("model_returned"),
            "case_id": r["case_id"], "pmcid": c.get("pmcid"), "organ_system": c.get("system"),
            "pilot_case": bool(c.get("pilot")), "gold": c["gold"], "condition": r["condition"], "repeat": r["repeat"],
            "revealed_findings": "; ".join(c["menu"][i]["label"] for i in revealed if i < len(c["menu"])),
            "revealed_has_key": int(any(c["menu"][i].get("key") for i in revealed if i < len(c["menu"]))),
            "dx1": dx[0], "dx2": dx[1], "dx3": dx[2],
            "verdict1": verdicts[0] or "", "verdict2": verdicts[1] or "", "verdict3": verdicts[2] or "",
            "verdict_sources": ";".join(srcs), "top1": r["top1"], "top3": r["top3"],
            "parse_ok": r["parse_ok"], "format_retries": r["format_retries"], "refused": bool(r.get("refused")),
            "est_cost_usd": r.get("est_cost_usd"), "started_at": r.get("started_at"),
        })
    A.write_csv(out / "responses_scored.csv", resp_rows)

    # ------------------------------------------------------------ 2. case-level (unit of inference)
    case_long, case_wide = [], []
    cm_cache = {(s, cd, m): case_means(main_, s, cd, m, case_ids) for s in systems for cd in conds for m in ("top1", "top3")}
    for i, cid in enumerate(case_ids):
        c = by_id[cid]
        wide = {"case_id": cid, "pmcid": c.get("pmcid"), "organ_system": c.get("system"),
                "pilot_case": bool(c.get("pilot")), "gold": c["gold"], "menu_size": len(c["menu"]),
                "has_key_finding": int(any(m.get("key") for m in c["menu"]))}
        for s in systems:
            for cd in conds:
                t1, t3 = cm_cache[(s, cd, "top1")][i], cm_cache[(s, cd, "top3")][i]
                case_long.append({"case_id": cid, "organ_system": c.get("system"), "pilot_case": bool(c.get("pilot")),
                                  "gold": c["gold"], "system": s, "condition": cd, "top1_mean": t1, "top3_mean": t3})
                wide[f"{s}_{cd}_top1"] = t1
        allv = [wide[f"{s}_{cd}_top1"] for s in systems for cd in conds]
        wide["mean_top1_all"] = float(np.nanmean(allv))
        wide["all_missed_FULL"] = int(all(wide[f"{s}_FULL_top1"] == 0 for s in systems))
        case_wide.append(wide)
    A.write_csv(out / "case_level_long.csv", case_long)
    A.write_csv(out / "case_level_wide.csv", case_wide)
    hardest = sorted(case_wide, key=lambda w: w["mean_top1_all"])[:15]
    A.write_csv(out / "hardest_cases.csv", hardest)

    # ------------------------------------------------------------ 3. pre-specified tables (same as 06_analyze)
    acc = A.accuracy_table(main_, case_ids, conds, B, seed)
    A.write_csv(out / "accuracy_main.csv", acc)
    prim = A.primary_contrasts(main_, case_ids, B, seed)
    A.write_csv(out / "contrasts_primary.csv", prim)
    proc = A.process_table(main_)
    A.write_csv(out / "process.csv", proc)
    keyh = A.selection_table(main_, by_id)
    A.write_csv(out / "selection_key_hits.csv", keyh)
    cons = A.consistency_table(main_, conds)
    A.write_csv(out / "consistency.csv", cons)
    sens_defs = {
        "partial_as_match": (A.score_records(records, entries, partial_as_match=True, cases_by_id=by_id,
                                             provisional_majority=a.provisional_majority)[0], case_ids),
        "repeat1_only": ([r for r in main_ if r["repeat"] == 1], case_ids),
        "nonpilot_cases": (main_, [c for c in case_ids if not by_id[c].get("pilot")]),
    }
    sens_rows = []
    for name, (recs, ids) in sens_defs.items():
        for r in A.primary_contrasts([x for x in recs if x.get("arm", "main") == "main"], ids, B, seed):
            sens_rows.append({"analysis": name, **r})
    A.write_csv(out / "sensitivity_h2.csv", sens_rows)

    # ------------------------------------------------------------ 4. EXPLORATORY tables
    # 4a. between-system differences per condition (paired bootstrap; own Holm family; not pre-specified)
    bs = []
    for cd in conds:
        for s1, s2 in combinations(systems, 2):
            r = boot_ci(diff, [cm_cache[(s1, cd, "top1")], cm_cache[(s2, cd, "top1")]], B=B, seed=seed)
            bs.append({"id": f"X:{cd}:{s1}-{s2}", "condition": cd, "contrast": f"{s1} - {s2} (top-1)", **r})
    adj = holm({r["id"]: r["p"] for r in bs})
    for r in bs:
        r["p_holm_exploratory"] = adj[r["id"]]
    A.write_csv(out / "exploratory_between_system.csv", bs)
    # 4b. FULL - SEL information shortfall
    short = []
    for s in systems:
        r = boot_ci(diff, [cm_cache[(s, "FULL", "top1")], cm_cache[(s, "SEL", "top1")]], B=B, seed=seed)
        short.append({"system": s, "contrast": "FULL - SEL (top-1)", **r})
    A.write_csv(out / "exploratory_info_shortfall.csv", short)
    # 4c. by organ system (descriptive; small n per stratum)
    organ = []
    for og in sorted({by_id[c].get("system") for c in case_ids}):
        ids = [c for c in case_ids if by_id[c].get("system") == og]
        row = {"organ_system": og, "n_cases": len(ids)}
        for s in systems:
            for cd in conds:
                row[f"{s}_{cd}_top1"] = float(np.mean(case_means(main_, s, cd, "top1", ids)))
        organ.append(row)
    A.write_csv(out / "exploratory_by_organ_system.csv", organ)
    # 4d. which evidence categories each system chose in SEL
    choice = collections.defaultdict(collections.Counter)
    n_sel = collections.Counter()
    for r in main_:
        if r["condition"] == "SEL" and r.get("revealed"):
            n_sel[r["system"]] += 1
            for i in r["revealed"]:
                choice[r["system"]][by_id[r["case_id"]]["menu"][i]["label"]] += 1
    labels = sorted({lab for s in choice for lab in choice[s]}, key=lambda x: -sum(choice[s][x] for s in choice))
    ch_rows = [{"finding_category": lab, **{f"{s}_share_of_SEL": choice[s][lab] / n_sel[s] for s in systems}}
               for lab in labels]
    A.write_csv(out / "exploratory_selection_categories.csv", ch_rows)
    # 4e. agreement of SEL choices between systems (same case & repeat)
    sel_map = {(r["system"], r["case_id"], r["repeat"]): frozenset(r.get("revealed") or []) for r in main_
               if r["condition"] == "SEL"}
    agree = []
    for s1, s2 in combinations(systems, 2):
        keys = [(c, k) for (s, c, k) in sel_map if s == s1 and (s2, c, k) in sel_map]
        same = np.mean([sel_map[(s1, c, k)] == sel_map[(s2, c, k)] for c, k in keys])
        overlap = np.mean([len(sel_map[(s1, c, k)] & sel_map[(s2, c, k)]) > 0 for c, k in keys])
        agree.append({"pair": f"{s1} vs {s2}", "n": len(keys), "identical_pair": same, "share_ge1_finding": overlap})
    A.write_csv(out / "exploratory_selection_agreement.csv", agree)
    # 4f. cost
    cost = []
    for s in systems:
        rs = [r for r in main_ if r["system"] == s]
        row = {"system": s, "n_responses": len(rs), "est_cost_usd_total": sum(float(r.get("est_cost_usd") or 0) for r in rs)}
        for cd in conds:
            rc = [float(r.get("est_cost_usd") or 0) for r in rs if r["condition"] == cd]
            row[f"mean_cost_{cd}"] = float(np.mean(rc)) if rc else np.nan
        cost.append(row)
    A.write_csv(out / "cost_by_system.csv", cost)
    A.write_csv(out / "verdict_sources.csv", [{"source": k, "n_dx_slots": v} for k, v in src_count.most_common()])

    # ------------------------------------------------------------ 5. figures
    F.accuracy_bars(acc, "top1", out / "fig_top1.png")
    F.accuracy_bars(acc, "top3", out / "fig_top3.png")
    F.contrast_forest(prim, out / "fig_contrasts.png", "Selection gain (SEL - RAND, top-1)")
    F.case_set_figure(cases, out / "fig_case_set.png")
    jp = rdir / "out" / "judge_panel.md"
    if jp.exists():
        shutil.copy(jp, out / "judge_panel.md")

    # ------------------------------------------------------------ 6. REPORT.md
    accd = {(r["system"], r["condition"]): r for r in acc}
    L = [f"# Rare-disease diagnosis: results report ({date.today().isoformat()})\n"]
    if interim:
        L.append("> **INTERIM.** Split judge-panel verdicts are scored by panel majority"
                 + (" and pairs without a majority count as misses" if a.allow_pending else "")
                 + " until the blinded human review is imported. Numbers can still move by a few points.\n")
    L.append(f"**Design:** {len(case_ids)} MedR-Bench rare-disease cases × {', '.join(conds)} × "
             f"{cfg['study']['repeats']} repeats × {len(systems)} general models ({', '.join(systems)}); "
             "no web search. Unit of inference = case (repeats averaged), paired bootstrap "
             f"({B:,} resamples), Holm across the primary family. OpenEvidence not yet collected.\n")
    L.append("**Models (API-reported):** " + ", ".join(
        f"{s} = `{collections.Counter(r.get('model_returned') for r in main_ if r['system'] == s).most_common(1)[0][0]}`"
        for s in systems) + "\n")
    L.append("## 1. Accuracy\n")
    L.append(md_table([{"cond": cd, **{s: f"{pct(accd[(s, cd)]['top1'])} ({pct(accd[(s, cd)]['top1_lo'])}–"
                                          f"{pct(accd[(s, cd)]['top1_hi'])}) / {pct(accd[(s, cd)]['top3'])}"
                                       for s in systems}} for cd in conds],
                      [("cond", "Condition")] + [(s, f"{s} top-1 (95% CI) / top-3") for s in systems]))
    L.append("\n![Top-1 accuracy](fig_top1.png)\n")
    L.append("## 2. Primary hypothesis H2: selection gain (SEL − RAND, top-1)\n")
    L.append(md_table([{"id": r["id"], "est": pts(r["est"]), "ci": f"{pts(r['lo'])} to {pts(r['hi'])}",
                        "p": f"{r['p_holm']:.4f}"} for r in prim],
                      [("id", "Contrast"), ("est", "Estimate (pts)"), ("ci", "95% CI"), ("p", "p (Holm)")]))
    L.append("\n**Sensitivity analyses** (pre-specified):\n")
    L.append(md_table([{"a": r["analysis"], "id": r["id"], "est": pts(r["est"]),
                        "ci": f"{pts(r['lo'])} to {pts(r['hi'])}", "n": r["n"], "p": f"{r['p_holm']:.4f}"}
                       for r in sens_rows],
                      [("a", "Analysis"), ("id", "Contrast"), ("est", "Estimate"), ("ci", "95% CI"),
                       ("n", "Cases"), ("p", "p (Holm)")]))
    L.append("\n![Contrasts](fig_contrasts.png)\n")
    L.append("## 3. Secondary S2: selection quality without interpretation (key-hit lift)\n")
    L.append(md_table([{"s": r["system"], "o": pct(r["observed"]), "e": pct(r["expected_random"]),
                        "l": pts(r["lift"]), "n": r["n"]} for r in keyh],
                      [("s", "System"), ("o", "Chosen pair has key finding"), ("e", "Chance"),
                       ("l", "Lift (pts)"), ("n", "SEL responses")]))
    L.append("\nKeys are auto-flagged (uncurated) and exist for only a subset of cases: exploratory.\n")
    L.append("## 4. Exploratory (not pre-specified)\n")
    L.append("**Between-system top-1 differences** (paired bootstrap; Holm within this exploratory family):\n")
    L.append(md_table([{"c": r["condition"], "x": r["contrast"], "e": pts(r["est"]),
                        "ci": f"{pts(r['lo'])} to {pts(r['hi'])}", "p": f"{r['p_holm_exploratory']:.3f}"} for r in bs],
                      [("c", "Condition"), ("x", "Contrast"), ("e", "Est. (pts)"), ("ci", "95% CI"), ("p", "p (Holm)")]))
    L.append("\n**Information shortfall** (FULL − SEL, top-1): " + "; ".join(
        f"{r['system']} {pts(r['est'])} [{pts(r['lo'])}, {pts(r['hi'])}]" for r in short) + "\n")
    L.append("\n**Selection agreement between systems** (same case and repeat): " + "; ".join(
        f"{r['pair']}: identical pair {pct(r['identical_pair'])}, ≥ 1 shared finding {pct(r['share_ge1_finding'])}"
        for r in agree) + "\n")
    L.append("\n**Most-chosen evidence categories in SEL** (share of SEL responses that revealed it):\n")
    L.append(md_table([{"c": r["finding_category"], **{s: pct(r[f"{s}_share_of_SEL"]) for s in systems}}
                       for r in ch_rows[:8]], [("c", "Category")] + [(s, s) for s in systems]))
    L.append("\n**Repeat consistency** (Fleiss κ on correctness across 3 repeats):\n")
    L.append(md_table([{"s": s, **{cd: f"{next(r for r in cons if r['system'] == s and r['condition'] == cd)['fleiss_kappa_correct']:.2f}"
                                   for cd in conds}} for s in systems],
                      [("s", "System")] + [(cd, cd) for cd in conds]))
    n_all_miss = sum(w["all_missed_FULL"] for w in case_wide)
    L.append(f"\n**Hardest cases:** {n_all_miss} cases were missed by every system in FULL (all repeats). "
             "The 15 lowest-accuracy cases are in `hardest_cases.csv` (candidates for the error review).\n")
    L.append("## 5. Process, scoring and cost\n")
    L.append(md_table([{"s": r["system"], "n": r["n_responses"], "u": pct(r["unparseable_rate"]),
                        "f": pct(r["format_retry_rate"]), "rf": pct(r["refusal_rate"]),
                        "v": pct(r["sel_valid_choice_rate"]),
                        "c": f"${next(x for x in cost if x['system'] == r['system'])['est_cost_usd_total']:.2f}"}
                       for r in proc],
                      [("s", "System"), ("n", "Responses"), ("u", "Unparseable"), ("f", "Re-asked"),
                       ("rf", "Refused"), ("v", "Valid SEL picks"), ("c", "Est. cost")]))
    L.append("\n**Verdict sources** (diagnosis slots scored): " + ", ".join(f"{k} {v:,}" for k, v in src_count.most_common())
             + ". Judge-panel diagnostics: `judge_panel.md`.\n")
    L.append("## 6. Files in this folder\n")
    files = {
        "responses_scored.csv": "one row per response: answers, per-dx verdicts and their source, top-1/top-3, revealed findings",
        "case_level_long.csv / case_level_wide.csv": "per-case accuracy (mean over repeats), the unit of inference",
        "hardest_cases.csv": "15 lowest-accuracy cases (for qualitative error review)",
        "accuracy_main.csv, contrasts_primary.csv, sensitivity_h2.csv": "pre-specified tables",
        "selection_key_hits.csv, consistency.csv, process.csv": "secondary / process tables",
        "exploratory_*.csv": "between-system contrasts, FULL−SEL, organ systems, chosen categories, selection agreement",
        "cost_by_system.csv, verdict_sources.csv, judge_panel.md": "cost and scoring provenance",
        "fig_*.png": "figures",
    }
    L.append(md_table([{"f": f"`{k}`", "d": v} for k, v in files.items()], [("f", "File"), ("d", "Contents")]))
    (out / "REPORT.md").write_text("\n".join(L), encoding="utf-8")
    print(f"report + {len(list(out.glob('*.csv')))} CSV files -> {out}")


if __name__ == "__main__":
    main()
