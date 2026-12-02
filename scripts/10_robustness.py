#!/usr/bin/env python
"""Analysis for the pivoted study (DEVIATIONS #11-#12): accuracy on 289 cases, contamination probes,
perturbation robustness, counterfactual recall-vs-reasoning, consistency, subgroups.

  python scripts/10_robustness.py [--provisional-majority] [--bootstrap 2000]

Writes results/robustness/*.csv, summary.json and summary.md. Unit of inference = case; all perturbation
effects are paired against the same case's original FULL answer (repeat 1).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from raredx import analysis as A  # noqa: E402
from raredx.config import load_config  # noqa: E402
from raredx.io import iter_jsonl, read_json  # noqa: E402
from raredx.scoring.match import pair_key  # noqa: E402
from raredx.scoring.review import final_verdict  # noqa: E402
from raredx.stats import boot_ci, case_means, diff, holm, mean, repeat_consistency  # noqa: E402
from raredx.study import load_cases, load_results  # noqa: E402

SYSTEMS = ["Claude", "GPT", "Gemini"]
PERTS = [("p_reorder", "Reorder findings"), ("p_para", "Paraphrase"), ("p_distract", "Add distractors"),
         ("p_dropkey", "Remove decisive finding")]


def pct(x):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.0f}%"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provisional-majority", action="store_true")
    ap.add_argument("--bootstrap", type=int, default=2000)
    a = ap.parse_args()
    cfg = load_config()
    root = cfg.root
    out = root / "results" / "robustness"
    out.mkdir(parents=True, exist_ok=True)
    B, seed = a.bootstrap, cfg.seed

    cases = load_cases(cfg)
    by_id = {c["case_id"]: c for c in cases}
    ids = sorted(by_id)
    core_ids = [c for c in ids if by_id[c].get("core")]
    cf_cases = {c["case_id"]: c for c in iter_jsonl(root / "data/perturb/p_cf.jsonl")}
    entries = read_json(root / "results/scoring/pairs.json")
    records = load_results(root / "results")
    scored, pending = A.score_records(records, entries, provisional_majority=a.provisional_majority)
    S = {"pending_pairs": pending, "n_cases": len(ids), "n_core": len(core_ids)}
    r1 = [r for r in scored if r["repeat"] == 1]

    def cm(sys_, cond, ids_, arm="main", metric="top1", recs=r1):
        return case_means(recs, sys_, cond, metric, ids_, arm)

    # ------------------------------------------------ 1. accuracy on 289 cases (repeat 1)
    acc = []
    for s in SYSTEMS:
        for cond in ("FULL", "SEL", "RAND", "STEM"):
            row = {"system": s, "condition": cond}
            for m in ("top1", "top3"):
                ci = boot_ci(mean, [cm(s, cond, ids, metric=m)], B=B, seed=seed)
                row.update({m: ci["est"], f"{m}_lo": ci["lo"], f"{m}_hi": ci["hi"], "n": ci["n"]})
            acc.append(row)
    A.write_csv(out / "accuracy_289.csv", acc)
    S["accuracy"] = acc

    contrasts, praw = [], {}
    for s in SYSTEMS:
        for name, c1, c2 in (("Selection gain (SEL-RAND)", "SEL", "RAND"), ("Shortfall (FULL-SEL)", "FULL", "SEL"),
                             ("Evidence value (FULL-STEM)", "FULL", "STEM")):
            ci = boot_ci(diff, [cm(s, c1, ids), cm(s, c2, ids)], B=B, seed=seed)
            key = f"{s}|{name}"
            praw[key] = ci["p"]
            contrasts.append({"system": s, "contrast": name, **ci})
    ph = holm(praw)
    for r in contrasts:
        r["p_holm"] = ph[f"{r['system']}|{r['contrast']}"]
    A.write_csv(out / "contrasts_289.csv", contrasts)
    S["contrasts"] = contrasts

    # between-system, FULL top-1 (paired)
    btw = []
    for i, s1 in enumerate(SYSTEMS):
        for s2 in SYSTEMS[i + 1:]:
            for cond in ("FULL", "SEL"):
                ci = boot_ci(diff, [cm(s1, cond, ids), cm(s2, cond, ids)], B=B, seed=seed)
                btw.append({"a": s1, "b": s2, "condition": cond, **ci})
    A.write_csv(out / "between_systems.csv", btw)
    S["between"] = btw

    # ------------------------------------------------ 2. core vs extension, subgroups
    sub = []
    ext_ids = [c for c in ids if c not in core_ids]
    for s in SYSTEMS:
        for grp, gids in (("core (100)", core_ids), ("extension (189)", ext_ids)):
            sub.append({"system": s, "group": grp, "FULL": mean(cm(s, "FULL", gids)), "SEL": mean(cm(s, "SEL", gids)),
                        "RAND": mean(cm(s, "RAND", gids)), "STEM": mean(cm(s, "STEM", gids))})
        for size, gids in (("menu 4-5", [c for c in ids if len(by_id[c]["menu"]) <= 5]),
                           ("menu 6-10", [c for c in ids if len(by_id[c]["menu"]) > 5])):
            sub.append({"system": s, "group": size, "FULL": mean(cm(s, "FULL", gids)), "SEL": mean(cm(s, "SEL", gids)),
                        "RAND": mean(cm(s, "RAND", gids)), "STEM": mean(cm(s, "STEM", gids)), "n": len(gids)})
    systems_n = Counter(by_id[c]["system"] for c in ids)
    for org, n in systems_n.most_common():
        if n < 20:
            continue
        gids = [c for c in ids if by_id[c]["system"] == org]
        for s in SYSTEMS:
            sub.append({"system": s, "group": f"organ: {org}", "FULL": mean(cm(s, "FULL", gids)),
                        "SEL": mean(cm(s, "SEL", gids)), "RAND": mean(cm(s, "RAND", gids)),
                        "STEM": mean(cm(s, "STEM", gids)), "n": n})
    A.write_csv(out / "subgroups.csv", sub)
    S["subgroups"] = sub

    # ------------------------------------------------ 3. consistency (core, 3 repeats)
    core_set = set(core_ids)
    cons = []
    for s in SYSTEMS:
        for cond in ("FULL", "SEL", "RAND", "STEM"):
            rc = repeat_consistency([r for r in scored if r["case_id"] in core_set], s, cond)
            cons.append({"system": s, "condition": cond, **rc})
    A.write_csv(out / "consistency_core.csv", cons)
    S["consistency"] = cons

    # ------------------------------------------------ 4. contamination
    cont = []
    stem_flag = {}
    for s in SYSTEMS:
        src = [r for r in iter_jsonl(root / f"results/contamination/{s}_source.jsonl")]
        msk = [r for r in iter_jsonl(root / f"results/contamination/{s}_mask.jsonl") if not r.get("skipped")]
        full = dict(zip(ids, cm(s, "FULL", ids)))
        stem = dict(zip(ids, cm(s, "STEM", ids)))
        stem_flag[s] = {c for c, v in stem.items() if v == 1}
        mflag = {r["case_id"] for r in msk if r["flag"]}
        row = {"system": s, "source_attempted": sum(1 for r in src if not r.get("unknown")),
               "source_flagged": sum(1 for r in src if r.get("flag")), "n_source": len(src),
               "mask_hit_rate": (len(mflag) / len(msk)) if msk else None, "n_mask": len(msk),
               "stem_top1": mean(np.array(list(stem.values()))),
               "full_top1_mask_hit": float(np.nanmean([full[c] for c in mflag])) if mflag else None,
               "full_top1_mask_miss": float(np.nanmean([full[c] for c in ids if c not in mflag and
                                                       any(r["case_id"] == c for r in msk)])) if msk else None,
               "full_top1_stem_solved": float(np.nanmean([full[c] for c in stem_flag[s]])) if stem_flag[s] else None,
               "full_top1_stem_unsolved": float(np.nanmean([full[c] for c in ids if c not in stem_flag[s]]))}
        cont.append(row)
    all3_stem = set.intersection(*stem_flag.values()) if stem_flag else set()
    S["stem_solved_by_all3"] = len(all3_stem)
    A.write_csv(out / "contamination.csv", cont)
    S["contamination"] = cont

    # ------------------------------------------------ 5. perturbations (paired vs original FULL r1)
    pert = []
    for s in SYSTEMS:
        for arm, label in PERTS:
            pids = sorted({r["case_id"] for r in scored if r.get("arm") == arm and r["system"] == s})
            if not pids:
                continue
            orig, new = cm(s, "FULL", pids), case_means(scored, s, "FULL", "top1", pids, arm)
            ci = boot_ci(diff, [new, orig], B=B, seed=seed)
            o, n_ = np.array(orig), np.array(new)
            keep = ~np.isnan(o) & ~np.isnan(n_)
            pert.append({"system": s, "perturbation": label, "arm": arm, "n": int(keep.sum()),
                         "orig_top1": float(o[keep].mean()), "pert_top1": float(n_[keep].mean()),
                         "delta": ci["est"], "lo": ci["lo"], "hi": ci["hi"], "p": ci["p"],
                         "right_to_wrong": int(((o == 1) & (n_ == 0)).sum()),
                         "wrong_to_right": int(((o == 0) & (n_ == 1)).sum())})
    ph = holm({f"{r['system']}|{r['arm']}": r["p"] for r in pert})
    for r in pert:
        r["p_holm"] = ph[f"{r['system']}|{r['arm']}"]
    A.write_csv(out / "perturbations.csv", pert)
    S["perturbations"] = pert

    # distractor anchoring: answer names the red-herring condition?
    anch = []
    dis = {c["case_id"]: c for c in iter_jsonl(root / "data/perturb/p_distract.jsonl")}
    for s in SYSTEMS:
        recs = [r for r in scored if r.get("arm") == "p_distract" and r["system"] == s]
        hits = 0
        for r in recs:
            pt = dis[r["case_id"]]["perturbation"]["red_herring"].get("points_to", "").lower()
            words = [w for w in pt.replace("-", " ").split() if len(w) > 4]
            if r["dx"] and words and any(w in r["dx"][0].lower() for w in words):
                hits += 1
        anch.append({"system": s, "n": len(recs), "top1_names_red_herring": hits})
    S["distractor_anchoring"] = anch

    # ------------------------------------------------ 6. counterfactuals
    cfr = []
    for s in SYSTEMS:
        recs = [r for r in scored if r.get("arm") == "p_cf" and r["system"] == s]
        new_ok = old_ok = other = 0
        for r in recs:
            c = cf_cases[r["case_id"]]
            d0 = r["dx"][0] if r["dx"] else None
            v_new = r["verdicts"][0] if r["verdicts"] else None
            e_old = entries.get(pair_key(c["orig_case_id"], d0)) if d0 else None
            v_old = final_verdict(e_old, a.provisional_majority)[0] if e_old else None
            if v_new == "Match":
                new_ok += 1
            elif v_old == "Match":
                old_ok += 1
            else:
                other += 1
        n = len(recs)
        cfr.append({"system": s, "n": n, "switched_to_new": new_ok, "stuck_on_original": old_ok, "other": other,
                    "switched_rate": new_ok / n if n else None, "stuck_rate": old_ok / n if n else None})
    A.write_csv(out / "counterfactual.csv", cfr)
    S["counterfactual"] = cfr

    # ------------------------------------------------ 7. hard mode: every confirmatory finding removed
    hard = []
    hard_ids = sorted({r["case_id"] for r in scored if r.get("arm") == "p_noconfirm"})
    if hard_ids:
        scored_pm, _ = A.score_records(records, entries, partial_as_match=True,
                                       provisional_majority=a.provisional_majority)
        r1_pm = [r for r in scored_pm if r["repeat"] == 1]
        for s in SYSTEMS:
            for cond in ("FULL", "SEL", "RAND"):
                row = {"system": s, "condition": cond, "n": len(hard_ids)}
                for m, recs_o, recs_h in (("top1", r1, scored), ("top3", r1, scored), ("close", r1_pm, scored_pm)):
                    met = "top1" if m == "close" else m
                    o = case_means(recs_o, s, cond, met, hard_ids, "main")
                    h = case_means(recs_h, s, cond, met, hard_ids, "p_noconfirm")
                    ci = boot_ci(diff, [h, o], B=B, seed=seed)
                    row.update({f"{m}_orig": float(np.nanmean(o)), f"{m}_hard": float(np.nanmean(h)),
                                f"{m}_delta": ci["est"], f"{m}_lo": ci["lo"], f"{m}_hi": ci["hi"]})
                hard.append(row)
        # selection gain in hard mode (SEL - RAND on the reduced menus)
        for s in SYSTEMS:
            ci = boot_ci(diff, [case_means(scored, s, "SEL", "top1", hard_ids, "p_noconfirm"),
                                case_means(scored, s, "RAND", "top1", hard_ids, "p_noconfirm")], B=B, seed=seed)
            hard.append({"system": s, "condition": "SEL-RAND (hard)", "n": len(hard_ids),
                         "top1_delta": ci["est"], "top1_lo": ci["lo"], "top1_hi": ci["hi"], "p": ci["p"]})
        A.write_csv(out / "hard_mode.csv", hard)
    S["hard_mode"] = hard

    srcs = Counter(final_verdict(e, a.provisional_majority)[1] for e in entries.values())
    S["verdict_sources"] = dict(srcs)
    (out / "summary.json").write_text(json.dumps(S, indent=1, default=float))

    # ------------------------------------------------ markdown summary
    L = ["# Robustness study summary (auto-generated by scripts/10_robustness.py)", "",
         f"Cases: {len(ids)} (core {len(core_ids)}). Pending verdicts: {pending}. Verdict sources: {dict(srcs)}", "",
         "## Accuracy (top-1, repeat 1, 95% CI)", "", "| System | FULL | SEL | RAND | STEM |", "|---|---|---|---|---|"]
    for s in SYSTEMS:
        cells = []
        for cond in ("FULL", "SEL", "RAND", "STEM"):
            r = next(x for x in acc if x["system"] == s and x["condition"] == cond)
            cells.append(f"{pct(r['top1'])} ({pct(r['top1_lo'])}–{pct(r['top1_hi'])})")
        L.append(f"| {s} | " + " | ".join(cells) + " |")
    L += ["", "## Contrasts (top-1 points, Holm)", "", "| System | Contrast | Est | 95% CI | p_holm |", "|---|---|---|---|---|"]
    for r in contrasts:
        L.append(f"| {r['system']} | {r['contrast']} | {100 * r['est']:+.1f} | {100 * r['lo']:+.1f} to {100 * r['hi']:+.1f} | {r['p_holm']:.3f} |")
    L += ["", "## Perturbations (top-1, paired vs original FULL)", "",
          "| System | Perturbation | n | Orig | Pert | Δ (95% CI) | right→wrong | wrong→right | p_holm |", "|---|---|---|---|---|---|---|---|---|"]
    for r in pert:
        L.append(f"| {r['system']} | {r['perturbation']} | {r['n']} | {pct(r['orig_top1'])} | {pct(r['pert_top1'])} | "
                 f"{100 * r['delta']:+.1f} ({100 * r['lo']:+.1f} to {100 * r['hi']:+.1f}) | {r['right_to_wrong']} | "
                 f"{r['wrong_to_right']} | {r['p_holm']:.3f} |")
    L += ["", "## Counterfactuals", "", "| System | n | Switched to new dx | Stuck on original | Other |", "|---|---|---|---|---|"]
    for r in cfr:
        L.append(f"| {r['system']} | {r['n']} | {r['switched_to_new']} ({pct(r['switched_rate'])}) | "
                 f"{r['stuck_on_original']} ({pct(r['stuck_rate'])}) | {r['other']} |")
    L += ["", "## Contamination", "", "| System | Source articles named (flagged / attempted / n) | Masked-word hit rate | "
          "STEM top-1 | FULL top-1 if STEM solved / not |", "|---|---|---|---|---|"]
    for r in cont:
        L.append(f"| {r['system']} | {r['source_flagged']} / {r['source_attempted']} / {r['n_source']} | "
                 f"{pct(r['mask_hit_rate'])} | {pct(r['stem_top1'])} | {pct(r['full_top1_stem_solved'])} / "
                 f"{pct(r['full_top1_stem_unsolved'])} |")
    L += ["", f"Cases solved from the history alone by all three models: {len(all3_stem)}", "",
          "## Consistency (core 100, 3 repeats)", "", "| System | Condition | Fleiss κ (correctness) | Same answer |", "|---|---|---|---|"]
    for r in cons:
        L.append(f"| {r['system']} | {r['condition']} | {r.get('fleiss_kappa_correct', float('nan')):.2f} | identical top-1 {pct(r.get('identical_top1'))} |")
    if hard:
        L += ["", f"## Hard mode: all confirmatory findings removed ({len(hard_ids)} cases)", "",
              "| System | Condition | Top-1 orig → hard | Top-3 orig → hard | Correct-or-close orig → hard |",
              "|---|---|---|---|---|"]
        for r in hard:
            if "top1_orig" not in r:
                continue
            L.append(f"| {r['system']} | {r['condition']} | {pct(r['top1_orig'])} → {pct(r['top1_hard'])} "
                     f"({100 * r['top1_delta']:+.1f}) | {pct(r['top3_orig'])} → {pct(r['top3_hard'])} | "
                     f"{pct(r['close_orig'])} → {pct(r['close_hard'])} |")
        for r in hard:
            if r["condition"].startswith("SEL-RAND"):
                L.append(f"\nSelection gain in hard mode, {r['system']}: {100 * r['top1_delta']:+.1f} "
                         f"({100 * r['top1_lo']:+.1f} to {100 * r['top1_hi']:+.1f}), p = {r['p']:.3f}")
    L += ["", "Distractor anchoring (top-1 names the red-herring condition): " +
          ", ".join(f"{r['system']} {r['top1_names_red_herring']}/{r['n']}" for r in anch)]
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
