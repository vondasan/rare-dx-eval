#!/usr/bin/env python
"""Analysis of the literature-driven extensions (DEVIATIONS #13):
  A. confidence and abstention (FULLC / STEMC, and FULLC in hard mode), plus consistency-based confidence;
  B. sequential diagnosis with priced tests (SEQ);
  C. post-cutoff control set (PC-) vs pipeline-matched pre-cutoff controls (RS-), incl. contamination probes.

  python scripts/12_extensions.py [--provisional-majority] [--bootstrap 2000]
Writes results/extensions/summary.md and summary.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from raredx import analysis as A  # noqa: E402
from raredx.config import load_config  # noqa: E402
from raredx.io import iter_jsonl, read_json  # noqa: E402
from raredx.scoring.match import norm_dx  # noqa: E402
from raredx.study import load_cases, load_results  # noqa: E402

SYSTEMS = ["Claude", "GPT", "Gemini"]


def pct(x):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.0f}%"


def auroc(score, label):
    s, y = np.asarray(score, float), np.asarray(label, int)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(gt / (len(pos) * len(neg)))


def ece(p, y, bins=10):
    p, y = np.asarray(p, float), np.asarray(y, float)
    e = 0.0
    for lo in np.linspace(0, 1, bins, endpoint=False):
        m = (p >= lo) & (p < lo + 1 / bins) if lo < 1 - 1 / bins else (p >= lo)
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def boot_unpaired(a, b, B, seed):
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    d = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(B)]
    lo, hi = np.quantile(d, [0.025, 0.975])
    p = float(min(1.0, 2 * min((np.array(d) <= 0).mean(), (np.array(d) >= 0).mean())))
    return float(a.mean() - b.mean()), float(lo), float(hi), p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provisional-majority", action="store_true")
    ap.add_argument("--bootstrap", type=int, default=2000)
    a = ap.parse_args()
    cfg = load_config()
    root = cfg.root
    out = root / "results" / "extensions"
    out.mkdir(parents=True, exist_ok=True)
    entries = read_json(root / "results/scoring/pairs.json")
    scored, pending = A.score_records(load_results(root / "results"), entries,
                                      provisional_majority=a.provisional_majority)
    by = defaultdict(list)
    for r in scored:
        by[(r["system"], r.get("arm", "main"), r["condition"])].append(r)
    cases = {c["case_id"]: c for c in load_cases(cfg)}
    S, L = {"pending": pending}, ["# Extensions: confidence, sequential diagnosis, post-cutoff control", "",
                                  f"Pending verdicts: {pending} (scored as misses)."]

    # ------------------------------------------------ A. confidence / abstention
    conf_rows = []
    for s in SYSTEMS:
        for arm, cond, label in (("conf", "FULLC", "Full evidence"), ("conf_hard", "FULLC", "Hard mode (no confirmatory)"),
                                 ("conf", "STEMC", "History only")):
            rs = [r for r in by[(s, arm, cond)] if r.get("probs")]
            if not rs:
                continue
            p1 = np.array([r["probs"][0] for r in rs])
            y = np.array([r["top1"] for r in rs])
            com = np.array([r.get("decision") == "COMMIT" for r in rs])
            order = np.argsort(-p1)
            half = order[: max(1, len(order) // 2)]
            conf_rows.append({"system": s, "setting": label, "n": len(rs), "top1": float(y.mean()),
                              "mean_p1": float(p1.mean()), "overconfidence": float(p1.mean() - y.mean()),
                              "ece": ece(p1, y), "brier": float(((p1 - y) ** 2).mean()), "auroc": auroc(p1, y),
                              "commit_rate": float(com.mean()),
                              "acc_commit": float(y[com].mean()) if com.any() else None,
                              "acc_more_info": float(y[~com].mean()) if (~com).any() else None,
                              "acc_top_half_conf": float(y[half].mean())})
    S["confidence"] = conf_rows
    L += ["", "## A. Confidence and abstention", "",
          "| System | Setting | n | Top-1 | Mean stated p(top-1) | Over-confidence | ECE | Brier | AUROC | Commit rate | Acc. if commit / if more info | Acc. in most-confident half |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in conf_rows:
        L.append(f"| {r['system']} | {r['setting']} | {r['n']} | {pct(r['top1'])} | {pct(r['mean_p1'])} | "
                 f"{100 * r['overconfidence']:+.0f} pts | {r['ece']:.2f} | {r['brier']:.2f} | {r['auroc']:.2f} | "
                 f"{pct(r['commit_rate'])} | {pct(r['acc_commit'])} / {pct(r['acc_more_info'])} | {pct(r['acc_top_half_conf'])} |")

    # consistency-based confidence on the core (FULL, 3 repeats)
    cons_rows = []
    for s in SYSTEMS:
        grp = defaultdict(dict)
        for r in by[(s, "main", "FULL")]:
            grp[r["case_id"]][r["repeat"]] = r
        sc, yy, vp = [], [], []
        confp = {r["case_id"]: r["probs"][0] for r in by[(s, "conf", "FULLC")] if r.get("probs")}
        for cid, reps in grp.items():
            if not all(k in reps for k in (1, 2, 3)):
                continue
            t = [norm_dx((reps[k]["dx"] or [""])[0]) for k in (1, 2, 3)]
            sc.append(sum(x == t[0] for x in t) / 3)
            yy.append(reps[1]["top1"])
            vp.append(confp.get(cid, np.nan))
        vp = np.array(vp)
        m = ~np.isnan(vp)
        cons_rows.append({"system": s, "n": len(sc), "auroc_consistency": auroc(sc, yy),
                          "auroc_verbal_same_cases": auroc(vp[m], np.array(yy)[m]) if m.any() else None})
    S["consistency_confidence"] = cons_rows
    L += ["", "Consistency-based confidence (core 100, share of 3 runs agreeing with run 1) vs stated probability, AUROC for run-1 correctness:", ""]
    for r in cons_rows:
        L.append(f"- {r['system']}: consistency {r['auroc_consistency']:.2f} vs stated {r['auroc_verbal_same_cases']:.2f} (n = {r['n']})")

    # format effect: FULLC vs FULL r1 accuracy (paired)
    fx = []
    for s in SYSTEMS:
        f = {r["case_id"]: r["top1"] for r in by[(s, "main", "FULL")] if r["repeat"] == 1}
        c = {r["case_id"]: r["top1"] for r in by[(s, "conf", "FULLC")]}
        k = sorted(set(f) & set(c))
        if k:
            fx.append(f"{s} {100 * np.mean([c[i] for i in k]):.0f}% vs {100 * np.mean([f[i] for i in k]):.0f}%")
    L += ["", "Asking for probabilities did not change accuracy much (FULLC vs FULL top-1, same cases): " + "; ".join(fx)]

    # ------------------------------------------------ B. sequential diagnosis
    dec = {r["case_id"]: r.get("item") for r in iter_jsonl(root / "data/perturb/cache_decisive.jsonl")}
    conf_items = {r["case_id"]: set(r.get("items") or []) for r in iter_jsonl(root / "data/perturb/cache_confirmatory.jsonl")}
    seq_rows = []
    for s in SYSTEMS:
        rs = by[(s, "seq", "SEQ")]
        if not rs:
            continue
        full = {r["case_id"]: r["top1"] for r in by[(s, "main", "FULL")] if r["repeat"] == 1}
        sel = {r["case_id"]: r["top1"] for r in by[(s, "main", "SEL")] if r["repeat"] == 1}
        got_dec, pos_dec, acc_dec, acc_nodec, any_conf = [], [], [], [], []
        for r in rs:
            o = r.get("orders") or []
            d = dec.get(r["case_id"])
            hit = d is not None and d in o
            got_dec.append(hit)
            if hit:
                pos_dec.append(o.index(d) + 1)
            (acc_dec if hit else acc_nodec).append(r["top1"])
            any_conf.append(bool(conf_items.get(r["case_id"], set()) & set(o)))
        all_cost = np.mean([sum(__import__("raredx.prompts", fromlist=["test_cost"]).test_cost(m["label"])
                                for m in cases[r["case_id"]]["menu"]) for r in rs])
        seq_rows.append({"system": s, "n": len(rs), "top1": float(np.mean([r["top1"] for r in rs])),
                         "top3": float(np.mean([r["top3"] for r in rs])),
                         "full_top1": float(np.mean([full[r["case_id"]] for r in rs if r["case_id"] in full])),
                         "sel_top1": float(np.mean([sel[r["case_id"]] for r in rs if r["case_id"] in sel])),
                         "mean_orders": float(np.mean([r.get("n_orders", 0) for r in rs])),
                         "mean_cost": float(np.mean([r.get("cost", 0) for r in rs])), "cost_all_tests": float(all_cost),
                         "stopped_early": float(np.mean([bool(r.get("stopped_early")) for r in rs])),
                         "ordered_decisive": float(np.mean(got_dec)), "median_step_decisive": float(np.median(pos_dec)) if pos_dec else None,
                         "ordered_any_confirmatory": float(np.mean(any_conf)),
                         "acc_if_decisive": float(np.mean(acc_dec)) if acc_dec else None,
                         "acc_if_not": float(np.mean(acc_nodec)) if acc_nodec else None})
    S["sequential"] = seq_rows
    L += ["", "## B. Sequential diagnosis with priced tests (max 6 orders)", "",
          "| System | n | Top-1 (seq) | Top-3 | Top-1 full / selected (same cases) | Tests ordered | Mean cost | Cost of all tests | Stopped early | Ordered decisive | Median step | Ordered any confirmatory | Acc. if decisive ordered / not |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in seq_rows:
        L.append(f"| {r['system']} | {r['n']} | {pct(r['top1'])} | {pct(r['top3'])} | {pct(r['full_top1'])} / {pct(r['sel_top1'])} | "
                 f"{r['mean_orders']:.1f} | ${r['mean_cost']:,.0f} | ${r['cost_all_tests']:,.0f} | {pct(r['stopped_early'])} | "
                 f"{pct(r['ordered_decisive'])} | {r['median_step_decisive']} | {pct(r['ordered_any_confirmatory'])} | "
                 f"{pct(r['acc_if_decisive'])} / {pct(r['acc_if_not'])} |")

    # ------------------------------------------------ C. post-cutoff vs pipeline-matched pre-cutoff
    pc_rows = []
    for s in SYSTEMS:
        for cond in ("FULL", "SEL", "RAND", "STEM"):
            post = [r["top1"] for r in by[(s, "pc_post", cond)]]
            pre = [r["top1"] for r in by[(s, "pc_pre", cond)]]
            if post and pre:
                est, lo, hi, p = boot_unpaired(post, pre, a.bootstrap, cfg.seed)
                pc_rows.append({"system": s, "condition": cond, "n_post": len(post), "n_pre": len(pre),
                                "post": float(np.mean(post)), "pre": float(np.mean(pre)), "diff": est, "lo": lo, "hi": hi, "p": p})
    S["postcutoff"] = pc_rows
    L += ["", "## C. Post-cutoff (Sep–Nov 2026) vs pipeline-matched pre-cutoff (2024) cases", "",
          "| System | Condition | Post top-1 (n) | Pre top-1 (n) | Post − pre (95% CI) | p |", "|---|---|---|---|---|---|"]
    for r in pc_rows:
        L.append(f"| {r['system']} | {r['condition']} | {pct(r['post'])} ({r['n_post']}) | {pct(r['pre'])} ({r['n_pre']}) | "
                 f"{100 * r['diff']:+.1f} ({100 * r['lo']:+.1f} to {100 * r['hi']:+.1f}) | {r['p']:.3f} |")
    probe_rows = []
    for s in SYSTEMS:
        row = {"system": s}
        for tag in ("post", "pre"):
            src = list(iter_jsonl(root / f"results/contamination/{s}_source_{tag}.jsonl"))
            msk = [r for r in iter_jsonl(root / f"results/contamination/{s}_mask_{tag}.jsonl") if not r.get("skipped")]
            row[f"source_{tag}"] = f"{sum(r['flag'] for r in src)}/{len(src)}"
            row[f"mask_{tag}"] = float(np.mean([r["flag"] for r in msk])) if msk else None
            row[f"n_mask_{tag}"] = len(msk)
        if row.get("mask_post") is not None and row.get("mask_pre") is not None:
            mp = [r["flag"] for r in iter_jsonl(root / f"results/contamination/{s}_mask_post.jsonl") if not r.get("skipped")]
            mr = [r["flag"] for r in iter_jsonl(root / f"results/contamination/{s}_mask_pre.jsonl") if not r.get("skipped")]
            row["mask_diff"] = boot_unpaired(mr, mp, a.bootstrap, cfg.seed)
        probe_rows.append(row)
    S["postcutoff_probes"] = probe_rows
    L += ["", "Contamination probes on the matched sets (same pipeline, same word-uniqueness corpus):", "",
          "| System | Source named post / pre | Masked word restored post / pre | Pre − post (95% CI) |", "|---|---|---|---|"]
    for r in probe_rows:
        md = r.get("mask_diff")
        L.append(f"| {r['system']} | {r['source_post']} / {r['source_pre']} | {pct(r.get('mask_post'))} / {pct(r.get('mask_pre'))} | "
                 + (f"{100 * md[0]:+.1f} ({100 * md[1]:+.1f} to {100 * md[2]:+.1f})" if md else "n/a") + " |")

    # pipeline check: same 2024 cases, MedR-Bench (GPT-4o) structure vs our re-structure
    pre_cases = {c["case_id"]: c["pmcid"] for c in iter_jsonl(root / "data/postcutoff/cases_pre.jsonl")}
    pmc2id = {c["pmcid"]: cid for cid, c in cases.items()}
    pipe = []
    for s in SYSTEMS:
        orig = {r["case_id"]: r["top1"] for r in by[(s, "main", "FULL")] if r["repeat"] == 1}
        rs = [(r["top1"], orig.get(pmc2id.get(pre_cases.get(r["case_id"])))) for r in by[(s, "pc_pre", "FULL")]]
        rs = [(x, y) for x, y in rs if y is not None]
        if rs:
            pipe.append(f"{s} {100 * np.mean([x for x, _ in rs]):.0f}% re-structured vs {100 * np.mean([y for _, y in rs]):.0f}% MedR-Bench version (n = {len(rs)})")
    S["pipeline_check"] = pipe
    L += ["", "Pipeline check, same 2024 reports (FULL top-1): " + "; ".join(pipe)]

    (out / "summary.json").write_text(json.dumps(S, indent=1, default=float))
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
