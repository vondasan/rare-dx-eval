#!/usr/bin/env python
"""Rare vs non-rare control (DEVIATIONS #14).

  python scripts/16_rare_vs_nonrare.py [--provisional-majority] [--bootstrap 2000]
  -> results/nonrare/summary.md, summary.json, *.csv

Same pipeline on two MedR-Bench case sets: 289 frozen rare cases (Orphanet-matched, RD-) and 289 non-rare cases
(no Orphanet match, NR-, organ-system matched as far as the pool allows). Questions:
  1. Accuracy per condition (FULL/SEL/RAND/STEM), rare vs non-rare.
  2. Does removing the single decisive finding hurt rare and non-rare diagnosis equally?
     Per-case effect (perturbed - original FULL) is paired within case; rare vs non-rare is UNPAIRED (different
     cases), so the difference-in-differences uses an unpaired case bootstrap. Because baselines can differ, we also
     report the loss rate = share of FULL-correct cases that become wrong.
  3. Hard mode (every confirmatory finding removed), rare vs non-rare.
  4. Sensitivity: strict scoring (both other-family judges), organ-system re-weighting of non-rare to the rare mix,
     and stratification by the type of the decisive test.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from raredx import analysis as A  # noqa: E402
from raredx.config import load_config  # noqa: E402
from raredx.io import iter_jsonl, read_json  # noqa: E402
from raredx.scoring.match import pair_key  # noqa: E402
from raredx.stats import holm  # noqa: E402
from raredx.study import load_cases, load_results  # noqa: E402

SYSTEMS = ["Claude", "GPT", "Gemini"]
SETS = {  # name -> (main arm, decisive-removed arm, hard-mode arm, case file, decisive cache)
    "rare": ("main", "p_dropkey", "p_noconfirm", None, "data/perturb/cache_decisive.jsonl"),
    "nonrare": ("nr_main", "nr_dropkey", "nr_noconfirm", "data/nonrare/cases_nr.jsonl", "data/nonrare/cache_decisive.jsonl"),
}


def test_type(label: str) -> str:
    l = label.lower()
    if re.search(r"patholog|biops|histol|cytolog", l):
        return "pathology/biopsy"
    if re.search(r"genet|sequenc|mutation|karyo|exome", l):
        return "genetic"
    if re.search(r"imag|\bct\b|mri|x-ray|radiograph|ultrason|scan|echo|angio", l):
        return "imaging"
    if re.search(r"lab|blood|serum|urin|culture|csf|antibod|serolog|pcr", l):
        return "laboratory"
    return "other"


def strict_ok(e, excl):
    if not e:
        return False
    if e.get("auto") == "Match":
        return True
    v = (e.get("judge") or {}).get("votes", {})
    return all(v.get(j) == "Match" for j in SYSTEMS if j != excl)


def wmean(x, w):
    x, w = np.asarray(x, float), np.asarray(w, float)
    k = ~np.isnan(x)
    return float((x[k] * w[k]).sum() / w[k].sum()) if k.any() else np.nan


def boot_two(fa, fb, stat, B, seed):
    """Unpaired bootstrap of stat(sample_a, sample_b); fa/fb are per-case arrays (rows = cases)."""
    fa, fb = np.asarray(fa, float), np.asarray(fb, float)
    rng = np.random.default_rng(seed)
    est = stat(fa, fb)
    bs = np.array([stat(fa[rng.integers(0, len(fa), len(fa))], fb[rng.integers(0, len(fb), len(fb))]) for _ in range(B)])
    bs = bs[~np.isnan(bs)]
    lo, hi = np.quantile(bs, [0.025, 0.975])
    p = float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))
    return {"est": float(est), "lo": float(lo), "hi": float(hi), "p": p, "n_a": len(fa), "n_b": len(fb)}


def boot_one(f, stat, B, seed):
    f = np.asarray(f, float)
    rng = np.random.default_rng(seed)
    bs = np.array([stat(f[rng.integers(0, len(f), len(f))]) for _ in range(B)])
    bs = bs[~np.isnan(bs)]
    lo, hi = np.quantile(bs, [0.025, 0.975])
    return {"est": float(stat(f)), "lo": float(lo), "hi": float(hi), "n": len(f)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provisional-majority", action="store_true")
    ap.add_argument("--bootstrap", type=int, default=2000)
    a = ap.parse_args()
    cfg = load_config()
    root, B, seed = cfg.root, a.bootstrap, cfg.seed
    out = root / "results" / "nonrare"
    out.mkdir(parents=True, exist_ok=True)

    E = read_json(root / "results/scoring/pairs.json")
    scored, pending = A.score_records(load_results(root / "results"), E, provisional_majority=a.provisional_majority)
    R = {}   # (system, arm, condition, case_id) -> record (repeat 1)
    for r in scored:
        if r["repeat"] == 1:
            R[(r["system"], r.get("arm", "main"), r["condition"], r["case_id"])] = r

    cases, dtype, weight = {}, {}, {}
    for name, (_, _, _, cf, dc) in SETS.items():
        cs = load_cases(cfg, root / cf if cf else None)
        cases[name] = cs
        dec = {r["case_id"]: r for r in iter_jsonl(root / dc)}
        for c in cs:
            d = dec.get(c["case_id"], {})
            dtype[c["case_id"]] = test_type(c["menu"][d["item"]]["label"]) if d.get("ok") else "none"
    rare_mix = Counter(c["system"] for c in cases["rare"])
    nr_mix = Counter(c["system"] for c in cases["nonrare"])
    for c in cases["rare"]:
        weight[c["case_id"]] = 1.0
    for c in cases["nonrare"]:   # re-weight non-rare to the rare organ-system mix
        weight[c["case_id"]] = (rare_mix[c["system"]] / len(cases["rare"])) / (nr_mix[c["system"]] / len(cases["nonrare"]))

    def val(s, arm, cond, cid, strict=False):
        r = R.get((s, arm, cond, cid))
        if r is None:
            return np.nan
        if not strict:
            return float(r["top1"])
        return float(bool(r["dx"]) and strict_ok(E.get(pair_key(cid, r["dx"][0])), s))

    S = {"pending_pairs": pending, "n": {k: len(v) for k, v in cases.items()},
         "system_mix": {s: [rare_mix[s], nr_mix[s]] for s in sorted(set(rare_mix) | set(nr_mix))}}
    L = ["# Rare vs non-rare control (auto-generated by scripts/16_rare_vs_nonrare.py)", "",
         f"Rare {len(cases['rare'])} cases (RD-) vs non-rare {len(cases['nonrare'])} cases (NR-), same MedR-Bench source "
         f"and pipeline; top-1, repeat 1. Pending verdicts: {pending}. "
         f"Scoring: {'panel majority on splits (provisional)' if a.provisional_majority else 'final verdicts only'}.", ""]

    # ---------------------------------------------------------------- 1. accuracy per condition
    acc = []
    for s in SYSTEMS:
        for cond in ("FULL", "SEL", "RAND", "STEM"):
            row = {"system": s, "condition": cond}
            arr = {}
            for name, (arm, *_r) in SETS.items():
                arr[name] = np.array([val(s, arm, cond, c["case_id"]) for c in cases[name]])
                arr[name] = arr[name][~np.isnan(arr[name])]
                row[name] = float(arr[name].mean()) if len(arr[name]) else np.nan
                row[f"n_{name}"] = len(arr[name])
            if len(arr["rare"]) and len(arr["nonrare"]):
                ci = boot_two(arr["rare"], arr["nonrare"], lambda x, y: x.mean() - y.mean(), B, seed)
                row.update(diff=ci["est"], lo=ci["lo"], hi=ci["hi"], p=ci["p"])
            acc.append(row)
    A.write_csv(out / "accuracy.csv", acc)
    S["accuracy"] = acc
    L += ["## 1. Accuracy by condition (top-1)", "", "| System | Condition | Rare | Non-rare | Rare − non-rare (95% CI) |",
          "|---|---|---|---|---|"]
    for r in acc:
        if "diff" in r:
            L.append(f"| {r['system']} | {r['condition']} | {100 * r['rare']:.1f}% (n={r['n_rare']}) | "
                     f"{100 * r['nonrare']:.1f}% (n={r['n_nonrare']}) | {100 * r['diff']:+.1f} "
                     f"({100 * r['lo']:+.1f} to {100 * r['hi']:+.1f}) |")

    # ---------------------------------------------------------------- 2/3. removal effects, rare vs non-rare
    def effect_rows(s, name, pert_arm_idx, cond, strict=False):
        arm_main = SETS[name][0]
        arm_p = SETS[name][pert_arm_idx]
        rows = []
        for c in cases[name]:
            cid = c["case_id"]
            o, p_ = val(s, arm_main, cond, cid, strict), val(s, arm_p, cond, cid, strict)
            if not (np.isnan(o) or np.isnan(p_)):
                rows.append((o, p_, weight[cid], cid))
        return rows

    def stats_for(rows):
        f = np.array([(o, p_, w) for o, p_, w, _ in rows])
        return f

    drop = lambda f: f[:, 1].mean() - f[:, 0].mean()                       # noqa: E731  perturbed - original
    loss = lambda f: (1 - f[f[:, 0] == 1, 1]).mean() if (f[:, 0] == 1).any() else np.nan  # noqa: E731
    wdrop = lambda f: wmean(f[:, 1] - f[:, 0], f[:, 2])                     # noqa: E731
    keep = lambda f: f[:, 1].mean() / f[:, 0].mean() if f[:, 0].mean() > 0 else np.nan  # noqa: E731  retained share

    eff, praw = [], {}
    specs = [("Remove decisive finding", 1, "FULL"), ("Hard mode: FULL", 2, "FULL"), ("Hard mode: SEL", 2, "SEL"),
             ("Hard mode: RAND", 2, "RAND")]
    for label, idx, cond in specs:
        for scoring in ("panel", "strict"):
            for s in SYSTEMS:
                fr = stats_for(effect_rows(s, "rare", idx, cond, scoring == "strict"))
                fn = stats_for(effect_rows(s, "nonrare", idx, cond, scoring == "strict"))
                if len(fr) == 0 or len(fn) == 0:
                    continue
                row = {"test": label, "scoring": scoring, "system": s, "n_rare": len(fr), "n_nonrare": len(fn),
                       "orig_rare": fr[:, 0].mean(), "pert_rare": fr[:, 1].mean(),
                       "orig_nonrare": fn[:, 0].mean(), "pert_nonrare": fn[:, 1].mean(),
                       "drop_rare": drop(fr), "drop_nonrare": drop(fn),
                       "loss_rare": loss(fr), "loss_nonrare": loss(fn),
                       "keep_rare": keep(fr), "keep_nonrare": keep(fn)}
                for k, fn_ in (("did", lambda x, y: drop(x) - drop(y)), ("loss_diff", lambda x, y: loss(x) - loss(y)),
                               ("keep_diff", lambda x, y: keep(x) - keep(y))):
                    ci = boot_two(fr, fn, fn_, B, seed)
                    row.update({k: ci["est"], f"{k}_lo": ci["lo"], f"{k}_hi": ci["hi"], f"{k}_p": ci["p"]})
                if scoring == "panel":
                    ci = boot_two(fr, fn, lambda x, y: drop(x) - wdrop(y), B, seed)
                    row.update(did_w=ci["est"], did_w_lo=ci["lo"], did_w_hi=ci["hi"])
                    praw[f"{label}|{s}"] = row["did_p"]
                eff.append(row)
    ph = holm(praw)
    for r in eff:
        if r["scoring"] == "panel":
            r["did_p_holm"] = ph[f"{r['test']}|{r['system']}"]
    A.write_csv(out / "removal_effects.csv", eff)
    S["removal_effects"] = eff

    # pooled across the three models (model-neutral headline): per-case mean over models
    pooled = []
    for label, idx, cond in specs:
        fr_all, fn_all = [], []
        for name, sink in (("rare", fr_all), ("nonrare", fn_all)):
            per = defaultdict(list)
            for s in SYSTEMS:
                for o, p_, w, cid in effect_rows(s, name, idx, cond):
                    per[cid].append((o, p_, w))
            for cid, v in per.items():
                if len(v) == len(SYSTEMS):
                    v = np.array(v)
                    sink.append((v[:, 0].mean(), v[:, 1].mean(), v[0, 2]))
        fr, fn = np.array(fr_all), np.array(fn_all)
        if len(fr) and len(fn):
            row = {"test": label, "n_rare": len(fr), "n_nonrare": len(fn), "orig_rare": fr[:, 0].mean(),
                   "pert_rare": fr[:, 1].mean(), "orig_nonrare": fn[:, 0].mean(), "pert_nonrare": fn[:, 1].mean(),
                   "drop_rare": drop(fr), "drop_nonrare": drop(fn), "keep_rare": keep(fr), "keep_nonrare": keep(fn)}
            for k, fn_ in (("did", lambda x, y: drop(x) - drop(y)), ("keep_diff", lambda x, y: keep(x) - keep(y)),
                           ("did_w", lambda x, y: drop(x) - wdrop(y))):
                ci = boot_two(fr, fn, fn_, B, seed)
                row.update({k: ci["est"], f"{k}_lo": ci["lo"], f"{k}_hi": ci["hi"], f"{k}_p": ci["p"]})
            pooled.append(row)
    A.write_csv(out / "pooled.csv", pooled)
    S["pooled"] = pooled

    def ci_s(r, k, pts=True):
        m = 100 if pts else 100
        return f"{m * r[k]:+.1f} ({m * r[k + '_lo']:+.1f} to {m * r[k + '_hi']:+.1f})"

    L += ["", "## 2. Removing information: does it hurt rare and non-rare diagnosis equally?", "",
          "Drop = perturbed − original top-1 (points, paired within case). DiD = rare drop − non-rare drop "
          "(negative = rare hurt more; unpaired bootstrap, Holm across 3 models × 4 tests). Loss rate = share of "
          "originally correct cases that become wrong.", "",
          "### Pooled over the three models (per-case mean)", "",
          "| Test | Rare: orig → pert (drop) | Non-rare: orig → pert (drop) | DiD (95% CI) | DiD, system-weighted | Retained share: rare vs non-rare (diff) |",
          "|---|---|---|---|---|---|"]
    for r in pooled:
        L.append(f"| {r['test']} | {100 * r['orig_rare']:.1f} → {100 * r['pert_rare']:.1f} ({100 * r['drop_rare']:+.1f}) | "
                 f"{100 * r['orig_nonrare']:.1f} → {100 * r['pert_nonrare']:.1f} ({100 * r['drop_nonrare']:+.1f}) | "
                 f"{ci_s(r, 'did')} | {ci_s(r, 'did_w')} | {100 * r['keep_rare']:.0f}% vs {100 * r['keep_nonrare']:.0f}% "
                 f"({ci_s(r, 'keep_diff')}) |")
    L += ["", "### Per model", "",
          "| Test | System | Scoring | Rare drop | Non-rare drop | DiD (95% CI) | p_holm | Loss rate rare vs non-rare (diff, 95% CI) |",
          "|---|---|---|---|---|---|---|---|"]
    for r in eff:
        ph_ = f"{r['did_p_holm']:.3f}" if "did_p_holm" in r else "–"
        L.append(f"| {r['test']} | {r['system']} | {r['scoring']} | {100 * r['drop_rare']:+.1f} "
                 f"({100 * r['orig_rare']:.0f}→{100 * r['pert_rare']:.0f}) | {100 * r['drop_nonrare']:+.1f} "
                 f"({100 * r['orig_nonrare']:.0f}→{100 * r['pert_nonrare']:.0f}) | {ci_s(r, 'did')} | {ph_} | "
                 f"{100 * r['loss_rare']:.0f}% vs {100 * r['loss_nonrare']:.0f}% ({ci_s(r, 'loss_diff')}) |")

    # ---------------------------------------------------------------- 4. by decisive-test type (pooled over models)
    strat = []
    for name in SETS:
        per = defaultdict(list)
        for s in SYSTEMS:
            for o, p_, _, cid in effect_rows(s, name, 1, "FULL"):
                per[cid].append((o, p_))
        groups = defaultdict(list)
        for cid, v in per.items():
            if len(v) == len(SYSTEMS):
                v = np.array(v)
                groups[dtype[cid]].append((v[:, 0].mean(), v[:, 1].mean()))
        for g, rows in groups.items():
            f = np.array(rows)
            ci = boot_one(f, lambda x: x[:, 1].mean() - x[:, 0].mean(), B, seed)
            strat.append({"set": name, "test_type": g, "n": len(f), "orig": f[:, 0].mean(), "pert": f[:, 1].mean(),
                          "drop": ci["est"], "lo": ci["lo"], "hi": ci["hi"]})
    A.write_csv(out / "by_test_type.csv", strat)
    S["by_test_type"] = strat
    L += ["", "## 3. Decisive-finding removal by type of decisive test (pooled over models)", "",
          "| Decisive test | Rare: n, orig → pert, drop (95% CI) | Non-rare: n, orig → pert, drop (95% CI) |", "|---|---|---|"]
    for g in ("pathology/biopsy", "imaging", "genetic", "laboratory", "other"):
        cells = []
        for name in SETS:
            r = next((x for x in strat if x["set"] == name and x["test_type"] == g), None)
            cells.append("–" if r is None else f"{r['n']}, {100 * r['orig']:.0f} → {100 * r['pert']:.0f}, "
                         f"{100 * r['drop']:+.1f} ({100 * r['lo']:+.1f} to {100 * r['hi']:+.1f})")
        L.append(f"| {g} | " + " | ".join(cells) + " |")

    # ---------------------------------------------------------------- 5. why are rare cases easier? (pooled FULL)
    compound = re.compile(r"(?i)\b(with|due to|secondary to|associated|and|complicated|caused by|following|induced)\b")
    why = []

    def pooled_acc(cs, arm, cond="FULL"):
        v = []
        for c in cs:
            x = [val(s, arm, cond, c["case_id"]) for s in SYSTEMS]
            if not any(np.isnan(x)):
                v.append(np.mean(x))
        return np.array(v)

    for name, (arm, *_r) in SETS.items():
        cs = cases[name]
        groups = {
            "all": cs,
            "finding names the disease": [c for c in cs if any(m.get("oracle") for m in c["menu"])],
            "no finding names the disease": [c for c in cs if not any(m.get("oracle") for m in c["menu"])],
            "single-entity gold label": [c for c in cs if not compound.search(c["gold"])],
            "compound gold label": [c for c in cs if compound.search(c["gold"])],
        }
        for g, sub in groups.items():
            v = pooled_acc(sub, arm)
            ci = boot_one(v, np.mean, B, seed) if len(v) else {"est": np.nan, "lo": np.nan, "hi": np.nan}
            why.append({"set": name, "group": g, "n": len(v), "acc": ci["est"], "lo": ci["lo"], "hi": ci["hi"]})
        n_wrong = n_partial = 0
        for c in cs:
            for s in SYSTEMS:
                r = R.get((s, arm, "FULL", c["case_id"]))
                if r and r["dx"] and not r["top1"]:
                    votes = list(((E.get(pair_key(c["case_id"], r["dx"][0])) or {}).get("judge") or {}).get("votes", {}).values())
                    n_wrong += 1
                    n_partial += votes.count("Partial") >= 2
        why.append({"set": name, "group": "wrong top-1 judged Partial (close)", "n": n_wrong,
                    "acc": n_partial / max(n_wrong, 1), "lo": np.nan, "hi": np.nan})
    # gap within label-type strata (unpaired bootstrap)
    for g in ("single-entity gold label", "compound gold label", "finding names the disease", "no finding names the disease"):
        sel = {}
        for name, (arm, *_r) in SETS.items():
            cs = cases[name]
            if "label" in g:
                keep = [c for c in cs if (compound.search(c["gold"]) is None) == g.startswith("single")]
            else:
                keep = [c for c in cs if any(m.get("oracle") for m in c["menu"]) == g.startswith("finding")]
            sel[name] = pooled_acc(keep, arm)
        ci = boot_two(sel["rare"], sel["nonrare"], lambda x, y: x.mean() - y.mean(), B, seed)
        why.append({"set": "rare − non-rare", "group": g, "n": len(sel["rare"]) + len(sel["nonrare"]),
                    "acc": ci["est"], "lo": ci["lo"], "hi": ci["hi"]})
    A.write_csv(out / "why_rare_easier.csv", why)
    S["why_rare_easier"] = why
    L += ["", "## 4. Why are rare cases easier with full evidence? (top-1, mean of 3 models)", "",
          "| Set | Group | n | Accuracy / rate (95% CI) |", "|---|---|---|---|"]
    for r in why:
        ci = "" if np.isnan(r["lo"]) else f" ({100 * r['lo']:.1f} to {100 * r['hi']:.1f})"
        sign = "+" if r["set"] == "rare − non-rare" and r["acc"] >= 0 else ""
        L.append(f"| {r['set']} | {r['group']} | {r['n']} | {sign}{100 * r['acc']:.1f}{ci} |")

    L += ["", "## Case mix", "", "| Organ system | Rare | Non-rare |", "|---|---|---|"]
    for s_, (x, y) in S["system_mix"].items():
        L.append(f"| {s_} | {x} | {y} |")
    (out / "summary.json").write_text(json.dumps(S, indent=1, default=float))
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
