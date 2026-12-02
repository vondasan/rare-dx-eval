#!/usr/bin/env python
"""Model-specific bias checks (docs/BIAS_AUDIT.md #1, #2, #7).

  python scripts/15_bias_checks.py [--provisional-majority]
  -> results/bias/summary.md, summary.json
A. Answer length: top-1 accuracy with original vs rule-shortened core answers (arm "coredx"), under the panel and
   under the strict "both other-family judges" rule; between-model gaps under each.
B. Prompt sensitivity (core 100): SEQ vs SEQ2 (no prices / no cost pressure); FULLC vs FULLC2 (reworded), full and
   hard mode. Are model behaviours and rankings stable?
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
from raredx.scoring.match import pair_key  # noqa: E402
from raredx.stats import boot_ci, diff  # noqa: E402

SYSTEMS = ["Claude", "GPT", "Gemini"]


def strict_ok(e, excl):
    if not e:
        return False
    if e.get("auto") == "Match":
        return True
    v = (e.get("judge") or {}).get("votes", {})
    return all(v.get(j) == "Match" for j in SYSTEMS if j != excl)


def ece(p, y, bins=10):
    p, y = np.asarray(p, float), np.asarray(y, float)
    e = 0.0
    for lo in np.linspace(0, 1, bins, endpoint=False):
        m = (p >= lo) & ((p < lo + 1 / bins) if lo < 1 - 1 / bins else (p <= 1))
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provisional-majority", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    root = cfg.root
    out = root / "results" / "bias"
    out.mkdir(parents=True, exist_ok=True)
    E = read_json(root / "results/scoring/pairs.json")
    from raredx.study import load_results
    scored, _ = A.score_records(load_results(root / "results"), E, provisional_majority=a.provisional_majority)
    by = defaultdict(dict)
    for r in scored:
        by[(r["system"], r.get("arm", "main"), r["condition"])][(r["case_id"], r["repeat"])] = r
    S, L = {}, ["# Model-specific bias checks", ""]

    # ---------------- A. answer length
    rows = []
    for cond in ("FULL", "SEL", "RAND", "STEM"):
        acc = {}
        for s in SYSTEMS:
            o = by[(s, "main", cond)]
            c = by[(s, "coredx", cond)]
            keys = sorted(k for k in o if k[1] == 1 and k in c)
            ids = [k[0] for k in keys]
            orig = np.array([o[k]["top1"] for k in keys], float)
            core = np.array([c[k]["top1"] for k in keys], float)
            so = np.array([bool(o[k]["dx"]) and strict_ok(E.get(pair_key(k[0], o[k]["dx"][0])), s) for k in keys], float)
            sc = np.array([bool(c[k]["dx"]) and strict_ok(E.get(pair_key(k[0], c[k]["dx"][0])), s) for k in keys], float)
            acc[s] = dict(ids=ids, orig=orig, core=core, so=so, sc=sc)
            ci = boot_ci(diff, [core, orig], B=2000, seed=cfg.seed)
            rows.append({"condition": cond, "system": s, "n": len(keys), "orig": orig.mean(), "core": core.mean(),
                         "delta": ci["est"], "lo": ci["lo"], "hi": ci["hi"], "strict_orig": so.mean(), "strict_core": sc.mean()})
        for i, s1 in enumerate(SYSTEMS):
            for s2 in SYSTEMS[i + 1:]:
                for key, lab in (("orig", "panel, original"), ("core", "panel, shortened"),
                                 ("so", "strict, original"), ("sc", "strict, shortened")):
                    ci = boot_ci(diff, [acc[s1][key], acc[s2][key]], B=2000, seed=cfg.seed)
                    rows.append({"condition": cond, "gap": f"{s1} − {s2}", "scoring": lab, "est": ci["est"],
                                 "lo": ci["lo"], "hi": ci["hi"], "p": ci["p"]})
    S["answer_length"] = rows
    L += ["## A. Answer length: original vs rule-shortened core answers (top-1, repeat 1, 289 cases)", "",
          "| Condition | System | Original | Shortened | Δ (95% CI) | Strict rule: original → shortened |", "|---|---|---|---|---|---|"]
    for r in rows:
        if "system" in r:
            L.append(f"| {r['condition']} | {r['system']} | {100 * r['orig']:.1f}% | {100 * r['core']:.1f}% | "
                     f"{100 * r['delta']:+.1f} ({100 * r['lo']:+.1f} to {100 * r['hi']:+.1f}) | "
                     f"{100 * r['strict_orig']:.1f}% → {100 * r['strict_core']:.1f}% |")
    L += ["", "Between-model gaps (points, 95% CI) under each scoring:", "", "| Condition | Gap | Panel, original | Panel, shortened | Strict, original | Strict, shortened |", "|---|---|---|---|---|---|"]
    gaps = defaultdict(dict)
    for r in rows:
        if "gap" in r:
            gaps[(r["condition"], r["gap"])][r["scoring"]] = r
    for (cond, g), d in gaps.items():
        cells = [f"{100 * d[k]['est']:+.1f} ({100 * d[k]['lo']:+.1f}, {100 * d[k]['hi']:+.1f})" for k in
                 ("panel, original", "panel, shortened", "strict, original", "strict, shortened")]
        L.append(f"| {cond} | {g} | " + " | ".join(cells) + " |")

    # ---------------- B. prompt sensitivity (core)
    core_ids = set((root / "data/perturb/core_ids.txt").read_text().split())
    dec = {r["case_id"]: r.get("item") for r in iter_jsonl(root / "data/perturb/cache_decisive.jsonl")}
    ps = []
    for s in SYSTEMS:
        for arm, cond, lab in (("seq", "SEQ", "SEQ original (priced, cost-aware)"), ("seq2", "SEQ2", "SEQ variant (no prices)")):
            rs = [r for (cid, _), r in by[(s, arm, cond)].items() if cid in core_ids]
            if rs:
                ps.append({"system": s, "setting": lab, "n": len(rs), "top1": np.mean([r["top1"] for r in rs]),
                           "orders": np.mean([r.get("n_orders", 0) for r in rs]),
                           "decisive": np.mean([dec.get(r["case_id"]) in (r.get("orders") or []) for r in rs])})
        for arm, cond, lab in (("conf", "FULLC", "Confidence original, full"), ("conf2", "FULLC2", "Confidence variant, full"),
                               ("conf_hard", "FULLC", "Confidence original, hard mode"), ("conf2_hard", "FULLC2", "Confidence variant, hard mode")):
            rs = [r for (cid, _), r in by[(s, arm, cond)].items() if cid in core_ids and r.get("probs")]
            if rs:
                p1 = np.array([r["probs"][0] for r in rs])
                y = np.array([r["top1"] for r in rs], float)
                ps.append({"system": s, "setting": lab, "n": len(rs), "top1": y.mean(), "mean_p1": p1.mean(),
                           "overconf": p1.mean() - y.mean(), "ece": ece(p1, y),
                           "commit": np.mean([r.get("decision") == "COMMIT" for r in rs])})
    S["prompt_sensitivity"] = ps
    L += ["", "## B. Prompt sensitivity (core 100 cases)", "",
          "| System | Setting | n | Top-1 | Tests ordered | Ordered decisive | Mean stated p | Over-confidence | ECE | Commit rate |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda x, pc=True: "" if x is None else (f"{100 * x:.0f}%" if pc else f"{x:.2f}")  # noqa: E731
    for r in ps:
        orders = f"{r['orders']:.1f}" if "orders" in r else ""
        overc = f"{100 * r['overconf']:+.0f} pts" if "overconf" in r else ""
        L.append(f"| {r['system']} | {r['setting']} | {r['n']} | {f(r['top1'])} | {orders} | "
                 f"{f(r.get('decisive'))} | {f(r.get('mean_p1'))} | {overc} | "
                 f"{f(r.get('ece'), False)} | {f(r.get('commit'))} |")
    # ranking stability
    rank = []
    for metric, settings in (("top1", ("SEQ original (priced, cost-aware)", "SEQ variant (no prices)")),
                             ("top1", ("Confidence original, full", "Confidence variant, full")),
                             ("overconf", ("Confidence original, hard mode", "Confidence variant, hard mode")),
                             ("commit", ("Confidence original, hard mode", "Confidence variant, hard mode"))):
        orders = []
        for st in settings:
            vals = {r["system"]: r.get(metric) for r in ps if r["setting"] == st}
            orders.append(" > ".join(sorted(vals, key=lambda k: -vals[k])) if len(vals) == 3 else "n/a")
        rank.append(f"- {metric} — {settings[0]}: {orders[0]} | {settings[1]}: {orders[1]}")
    L += ["", "Rankings under each prompt:", ""] + rank
    S["rankings"] = rank
    (out / "summary.json").write_text(json.dumps(S, indent=1, default=float))
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
