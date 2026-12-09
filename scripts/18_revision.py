#!/usr/bin/env python
"""Revision analyses requested in the TA review (DEVIATIONS #15).

  python scripts/18_revision.py analyze [--bootstrap 2000]       # no API calls
  python scripts/18_revision.py code-failures [--workers 8]      # F5: gpt-oss-120b codes wrong answers (cached, ~$0.5)
  python scripts/18_revision.py sheets                           # blinded human sheets (audit, hand checks)
  -> results/revision/summary.md, *.csv; results/revision/sheets/*.csv

Analyses (all top-1, repeat 1, panel majority on split verdicts as in the paper):
  F4  Giveaway stratification. Cases where a finding literally names the disease (menu "oracle" flag) vs not.
      Decisive removal is further split by whether the removed finding was the naming one, and whether another naming
      finding remains. Hard mode (no naming finding remains by construction) and its selection gain by stratum.
  L   Leakage sensitivity. Decisive removal without cases that keep another naming finding; hard mode without cases
      whose history (stem) names the disease.
  F2  Typical vs atypical presentation. Keyword flag on the source-article title ("unusual presentation", ...).
  W   Decisive-test-type re-weighting: non-rare drop re-weighted to the rare mix of decisive-test types.
  F5  Failure modes of wrong first choices (original case, decisive removed, hard mode), rare vs non-rare.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from raredx import analysis as A  # noqa: E402
from raredx import perturb as P  # noqa: E402
from raredx.config import load_config  # noqa: E402
from raredx.io import append_jsonl, iter_jsonl, read_json  # noqa: E402
from raredx.scoring.match import pair_key  # noqa: E402
from raredx.study import load_cases, load_results  # noqa: E402

_spec = importlib.util.spec_from_file_location("rvn", ROOT / "scripts" / "16_rare_vs_nonrare.py")
RVN = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(RVN)
SYSTEMS, SETS, boot_two, boot_one, test_type = RVN.SYSTEMS, RVN.SETS, RVN.boot_two, RVN.boot_one, RVN.test_type
PERT_FILES = {"rare": ("data/perturb/p_dropkey.jsonl", "data/perturb/p_noconfirm.jsonl"),
              "nonrare": ("data/nonrare/p_dropkey.jsonl", "data/nonrare/p_noconfirm.jsonl")}
OUT = ROOT / "results" / "revision"

ATYPICAL = re.compile(
    r"\b(atypical|unusual|uncommon|unexpected|unique|exceptional|peculiar|"
    r"rare (presentation|complication|manifestation|cause|form|variant|site|location|association|localization)|"
    r"first (report|case|description|reported)|masquerad\w*|mimick?\w*|disguis\w*|presenting as|presented as)\b", re.I)


# ------------------------------------------------------------------------------------------------ data
class Study:
    def __init__(self, provisional_majority=True):
        self.cfg = load_config()
        self.E = read_json(ROOT / "results/scoring/pairs.json")
        scored, self.pending = A.score_records(load_results(ROOT / "results"), self.E,
                                               provisional_majority=provisional_majority)
        self.R = {(r["system"], r.get("arm", "main"), r["condition"], r["case_id"]): r
                  for r in scored if r["repeat"] == 1}
        self.cases, self.dec, self.pert = {}, {}, {}
        for name, (_, _, _, cf, dc) in SETS.items():
            self.cases[name] = load_cases(self.cfg, ROOT / cf if cf else None)
            self.dec.update({r["case_id"]: r for r in iter_jsonl(ROOT / dc)})
            for kind, f in zip(("dropkey", "noconfirm"), PERT_FILES[name]):
                for c in iter_jsonl(ROOT / f):
                    self.pert[(kind, c["case_id"])] = c
        self.by_id = {c["case_id"]: c for cs in self.cases.values() for c in cs}

    def val(self, s, arm, cond, cid):
        r = self.R.get((s, arm, cond, cid))
        return np.nan if r is None else float(r["top1"])

    # case features
    def giveaway(self, cid):
        return any(m.get("oracle") for m in self.by_id[cid]["menu"])

    def removed_is_oracle(self, cid):
        d = self.dec.get(cid, {})
        return bool(d.get("ok")) and bool(self.by_id[cid]["menu"][d["item"]].get("oracle"))

    def oracle_left_after_drop(self, cid):
        p = self.pert.get(("dropkey", cid))
        return p is not None and any(m.get("oracle") for m in p["menu"])

    def stem_leak(self, cid):
        return bool(self.by_id[cid].get("stem_leak_phrases"))

    def dtype(self, cid):
        d = self.dec.get(cid, {})
        return test_type(self.by_id[cid]["menu"][d["item"]]["label"]) if d.get("ok") else "none"

    def atypical(self, cid):
        return bool(ATYPICAL.search(self.by_id[cid].get("title", "")))

    # paired (orig, pert) rows
    def rows(self, name, idx, cond, keep=lambda cid: True, systems=SYSTEMS, cond_orig=None):
        """Per case: mean over `systems` of (original, perturbed); case kept only if every system has both."""
        arm0, armp = SETS[name][0], SETS[name][idx]
        out = []
        for c in self.cases[name]:
            cid = c["case_id"]
            if not keep(cid):
                continue
            o = [self.val(s, arm0, cond_orig or cond, cid) for s in systems]
            p = [self.val(s, armp, cond, cid) for s in systems]
            if not (any(np.isnan(o)) or any(np.isnan(p))):
                out.append((np.mean(o), np.mean(p), cid))
        return out

    def gain_rows(self, name, arm_idx, keep=lambda cid: True, systems=SYSTEMS):
        """Per case: mean over systems of SEL - RAND in arm SETS[name][arm_idx] (0 = original, 2 = hard mode)."""
        arm = SETS[name][arm_idx]
        out = []
        for c in self.cases[name]:
            cid = c["case_id"]
            if not keep(cid):
                continue
            g = [self.val(s, arm, "SEL", cid) - self.val(s, arm, "RAND", cid) for s in systems]
            if not any(np.isnan(g)):
                out.append(np.mean(g))
        return np.array(out)


def f(rows):
    return np.array([(o, p) for o, p, _ in rows], float).reshape(-1, 2)


drop = lambda x: x[:, 1].mean() - x[:, 0].mean() if len(x) else np.nan  # noqa: E731


def pct(x, signed=True):
    return "–" if x is None or np.isnan(x) else (f"{100 * x:+.1f}" if signed else f"{100 * x:.1f}")


def ci_txt(d):
    return f"{pct(d['est'])} ({pct(d['lo'])} to {pct(d['hi'])})"


def drop_ci(x, B, seed):
    return boot_one(x, drop, B, seed) if len(x) >= 5 else {"est": drop(x), "lo": np.nan, "hi": np.nan, "n": len(x)}


def did_ci(x, y, B, seed):
    if len(x) < 5 or len(y) < 5:
        return {"est": drop(x) - drop(y) if len(x) and len(y) else np.nan, "lo": np.nan, "hi": np.nan, "p": np.nan}
    return boot_two(x, y, lambda a, b: drop(a) - drop(b), B, seed)


# ------------------------------------------------------------------------------------------------ analyze
def analyze(a):
    st = Study()
    B, seed = a.bootstrap, st.cfg.seed
    OUT.mkdir(parents=True, exist_ok=True)
    L = ["# Revision analyses (auto-generated by scripts/18_revision.py analyze)", "",
         "Top-1, repeat 1, panel majority on split verdicts (as in the paper). Drops are perturbed − original "
         "(points), averaged over the three models within case; 95% CIs from a case bootstrap "
         f"({B} resamples). DiD = rare drop − non-rare drop (unpaired bootstrap).", ""]
    S = {}

    # ---------------- F4: giveaway stratification
    strata = {"finding names the disease": st.giveaway, "no finding names the disease": lambda c: not st.giveaway(c)}
    rows_f4 = []
    for test, idx, cond in (("Remove decisive finding", 1, "FULL"), ("Hard mode", 2, "FULL")):
        for g, keep in strata.items():
            xs = {n: f(st.rows(n, idx, cond, keep)) for n in SETS}
            r = {"test": test, "stratum": g}
            for n, x in xs.items():
                d = drop_ci(x, B, seed)
                r.update({f"n_{n}": len(x), f"orig_{n}": x[:, 0].mean(), f"pert_{n}": x[:, 1].mean(),
                          f"drop_{n}": d["est"], f"drop_{n}_lo": d["lo"], f"drop_{n}_hi": d["hi"]})
            d = did_ci(xs["rare"], xs["nonrare"], B, seed)
            r.update(did=d["est"], did_lo=d["lo"], did_hi=d["hi"], did_p=d.get("p"))
            rows_f4.append(r)
        # giveaway − no-giveaway drop, within each set
        for n in SETS:
            x1, x0 = (f(st.rows(n, idx, cond, k)) for k in strata.values())
            d = did_ci(x1, x0, B, seed)
            rows_f4.append({"test": test, "stratum": f"{n}: names − does not name (difference in drop)",
                            "did": d["est"], "did_lo": d["lo"], "did_hi": d["hi"], "did_p": d.get("p")})
    A.write_csv(OUT / "f4_giveaway.csv", rows_f4)
    S["f4_giveaway"] = rows_f4

    L += ["## F4. Does a finding that names the disease drive the effect?", "",
          "| Test | Stratum | Rare: n, orig → pert, drop (95% CI) | Non-rare: n, orig → pert, drop (95% CI) | DiD (95% CI) |",
          "|---|---|---|---|---|"]
    for r in rows_f4:
        if "n_rare" not in r:
            continue
        cells = [f"{r[f'n_{n}']}, {pct(r[f'orig_{n}'], 0)} → {pct(r[f'pert_{n}'], 0)}, "
                 f"{pct(r[f'drop_{n}'])} ({pct(r[f'drop_{n}_lo'])} to {pct(r[f'drop_{n}_hi'])})" for n in SETS]
        L.append(f"| {r['test']} | {r['stratum']} | {cells[0]} | {cells[1]} | "
                 f"{pct(r['did'])} ({pct(r['did_lo'])} to {pct(r['did_hi'])}) |")
    L += ["", "Difference in drop between strata (names − does not name), within each set:", ""]
    for r in rows_f4:
        if "n_rare" not in r:
            L.append(f"- {r['test']}, {r['stratum']}: {pct(r['did'])} ({pct(r['did_lo'])} to {pct(r['did_hi'])}), "
                     f"p = {r['did_p']:.3f}")

    # decisive removal: three-way split
    three = {"removed finding named the disease": lambda c: st.removed_is_oracle(c),
             "another naming finding remains": lambda c: (not st.removed_is_oracle(c)) and st.oracle_left_after_drop(c),
             "no naming finding before or after": lambda c: not st.giveaway(c)}
    rows3 = []
    for g, keep in three.items():
        for n in SETS:
            x = f(st.rows(n, 1, "FULL", keep))
            d = drop_ci(x, B, seed)
            rows3.append({"set": n, "group": g, "n": len(x), "orig": x[:, 0].mean() if len(x) else np.nan,
                          "pert": x[:, 1].mean() if len(x) else np.nan, "drop": d["est"], "lo": d["lo"], "hi": d["hi"]})
    A.write_csv(OUT / "f4_decisive_threeway.csv", rows3)
    S["f4_decisive_threeway"] = rows3
    L += ["", "### Decisive removal by what the removed finding was", "",
          "| Group | Rare: n, orig → pert, drop (95% CI) | Non-rare: n, orig → pert, drop (95% CI) |", "|---|---|---|"]
    for g in three:
        cells = []
        for n in SETS:
            r = next(x for x in rows3 if x["set"] == n and x["group"] == g)
            cells.append(f"{r['n']}, {pct(r['orig'], 0)} → {pct(r['pert'], 0)}, {pct(r['drop'])} "
                         f"({pct(r['lo'])} to {pct(r['hi'])})")
        L.append(f"| {g} | " + " | ".join(cells) + " |")

    # per model, decisive removal and hard mode by giveaway stratum
    pm = []
    for test, idx in (("Remove decisive finding", 1), ("Hard mode", 2)):
        for g, keep in strata.items():
            for s in SYSTEMS:
                r = {"test": test, "stratum": g, "system": s}
                for n in SETS:
                    x = f(st.rows(n, idx, "FULL", keep, systems=[s]))
                    r.update({f"n_{n}": len(x), f"drop_{n}": drop(x)})
                pm.append(r)
    A.write_csv(OUT / "f4_per_model.csv", pm)
    L += ["", "### Per model (drop, points)", "", "| Test | Stratum | Model | Rare (n) | Non-rare (n) |", "|---|---|---|---|---|"]
    for r in pm:
        L.append(f"| {r['test']} | {r['stratum']} | {r['system']} | {pct(r['drop_rare'])} ({r['n_rare']}) | "
                 f"{pct(r['drop_nonrare'])} ({r['n_nonrare']}) |")

    # selection gain by stratum: original vs hard mode
    sg = []
    for g, keep in strata.items():
        for n in SETS:
            for lab, idx in (("original", 0), ("hard mode", 2)):
                keep2 = (lambda c, k=keep: k(c) and ("noconfirm", c) in st.pert) if idx == 2 else keep
                x = st.gain_rows(n, idx, keep2)
                d = boot_one(x, np.mean, B, seed) if len(x) >= 5 else {"est": np.nan, "lo": np.nan, "hi": np.nan}
                sg.append({"stratum": g, "set": n, "menu": lab, "n": len(x), "gain": d["est"], "lo": d["lo"], "hi": d["hi"]})
    A.write_csv(OUT / "f4_selection_gain.csv", sg)
    S["f4_selection_gain"] = sg
    L += ["", "### Selection gain (SEL − RAND, points) by stratum", "",
          "| Stratum | Set | Original menu (n) | Hard-mode menu (n) |", "|---|---|---|---|"]
    for g in strata:
        for n in SETS:
            o = next(x for x in sg if x["stratum"] == g and x["set"] == n and x["menu"] == "original")
            h = next(x for x in sg if x["stratum"] == g and x["set"] == n and x["menu"] == "hard mode")
            L.append(f"| {g} | {n} | {ci_txt({'est': o['gain'], 'lo': o['lo'], 'hi': o['hi']})} ({o['n']}) | "
                     f"{ci_txt({'est': h['gain'], 'lo': h['lo'], 'hi': h['hi']})} ({h['n']}) |")

    # ---------------- L: leakage sensitivity
    lk = []
    specs = [("Remove decisive finding", 1, "all cases", lambda c: True),
             ("Remove decisive finding", 1, "no naming finding left after removal",
              lambda c: not st.oracle_left_after_drop(c)),
             ("Hard mode", 2, "all cases", lambda c: True),
             ("Hard mode", 2, "history does not name the disease", lambda c: not st.stem_leak(c)),
             ("Hard mode", 2, "never had a naming finding", lambda c: not st.giveaway(c) and not st.stem_leak(c))]
    for test, idx, g, keep in specs:
        xs = {n: f(st.rows(n, idx, "FULL", keep)) for n in SETS}
        d = did_ci(xs["rare"], xs["nonrare"], B, seed)
        r = {"test": test, "subset": g, "did": d["est"], "did_lo": d["lo"], "did_hi": d["hi"]}
        for n, x in xs.items():
            r.update({f"n_{n}": len(x), f"pert_{n}": x[:, 1].mean(), f"drop_{n}": drop(x)})
        lk.append(r)
    A.write_csv(OUT / "leakage.csv", lk)
    S["leakage"] = lk
    L += ["", "## Leakage sensitivity", "",
          "| Test | Subset | Rare: n, accuracy after, drop | Non-rare: n, accuracy after, drop | DiD (95% CI) |",
          "|---|---|---|---|---|"]
    for r in lk:
        L.append(f"| {r['test']} | {r['subset']} | {r['n_rare']}, {pct(r['pert_rare'], 0)}%, {pct(r['drop_rare'])} | "
                 f"{r['n_nonrare']}, {pct(r['pert_nonrare'], 0)}%, {pct(r['drop_nonrare'])} | "
                 f"{pct(r['did'])} ({pct(r['did_lo'])} to {pct(r['did_hi'])}) |")

    # ---------------- F2: typical vs atypical presentation
    flags = [{"set": n, "case_id": c["case_id"], "title": c.get("title", ""), "gold": c["gold"],
              "atypical": int(st.atypical(c["case_id"])),
              "match": (ATYPICAL.search(c.get("title", "")) or [""])[0]} for n in SETS for c in st.cases[n]]
    A.write_csv(OUT / "f2_title_flags.csv", flags)
    at = []
    groups = {"typical (no flag)": lambda c: not st.atypical(c), "atypical (title flag)": st.atypical}
    for test, idx, cond in (("Full case accuracy", 1, "FULL"), ("Remove decisive finding", 1, "FULL"),
                            ("Hard mode", 2, "FULL")):
        for g, keep in groups.items():
            xs = {n: f(st.rows(n, idx, cond, keep)) for n in SETS}
            r = {"test": test, "group": g}
            if test == "Full case accuracy":
                for n in SETS:
                    v = np.array([np.mean([st.val(s, SETS[n][0], "FULL", c["case_id"]) for s in SYSTEMS])
                                  for c in st.cases[n] if keep(c["case_id"])])
                    v = v[~np.isnan(v)]
                    d = boot_one(v, np.mean, B, seed)
                    r.update({f"n_{n}": len(v), f"est_{n}": d["est"], f"lo_{n}": d["lo"], f"hi_{n}": d["hi"]})
                vr = np.array([np.mean([st.val(s, SETS["rare"][0], "FULL", c["case_id"]) for s in SYSTEMS])
                               for c in st.cases["rare"] if keep(c["case_id"])])
                vn = np.array([np.mean([st.val(s, SETS["nonrare"][0], "FULL", c["case_id"]) for s in SYSTEMS])
                               for c in st.cases["nonrare"] if keep(c["case_id"])])
                d = boot_two(vr[~np.isnan(vr)], vn[~np.isnan(vn)], lambda x, y: x.mean() - y.mean(), B, seed)
            else:
                for n, x in xs.items():
                    d1 = drop_ci(x, B, seed)
                    r.update({f"n_{n}": len(x), f"est_{n}": d1["est"], f"lo_{n}": d1["lo"], f"hi_{n}": d1["hi"]})
                d = did_ci(xs["rare"], xs["nonrare"], B, seed)
            r.update(diff=d["est"], diff_lo=d["lo"], diff_hi=d["hi"])
            at.append(r)
    # atypical − typical within non-rare
    for test, idx in (("Remove decisive finding", 1), ("Hard mode", 2)):
        for n in SETS:
            x1, x0 = (f(st.rows(n, idx, "FULL", k)) for k in (groups["atypical (title flag)"], groups["typical (no flag)"]))
            d = did_ci(x1, x0, B, seed)
            at.append({"test": test, "group": f"{n}: atypical − typical (difference in drop)",
                       "diff": d["est"], "diff_lo": d["lo"], "diff_hi": d["hi"], "p": d.get("p")})
    A.write_csv(OUT / "f2_atypical.csv", at)
    S["f2_atypical"] = at
    nflag = {n: sum(x["atypical"] for x in flags if x["set"] == n) for n in SETS}
    L += ["", "## F2. Typical vs atypical presentations (source-title keyword flag)", "",
          f"Flagged atypical: rare {nflag['rare']}/{len(st.cases['rare'])}, non-rare {nflag['nonrare']}/"
          f"{len(st.cases['nonrare'])}. Flags listed in f2_title_flags.csv (hand-check sheet in sheets/).", "",
          "| Measure | Group | Rare: n, value (95% CI) | Non-rare: n, value (95% CI) | Rare − non-rare (95% CI) |",
          "|---|---|---|---|---|"]
    for r in at:
        if "n_rare" not in r:
            continue
        sgn = r["test"] != "Full case accuracy"
        cells = [f"{r[f'n_{n}']}, {pct(r[f'est_{n}'], sgn)} ({pct(r[f'lo_{n}'], sgn)} to {pct(r[f'hi_{n}'], sgn)})"
                 for n in SETS]
        L.append(f"| {r['test']} | {r['group']} | {cells[0]} | {cells[1]} | "
                 f"{pct(r['diff'])} ({pct(r['diff_lo'])} to {pct(r['diff_hi'])}) |")
    L += [""]
    for r in at:
        if "n_rare" not in r:
            L.append(f"- {r['test']}, {r['group']}: {pct(r['diff'])} ({pct(r['diff_lo'])} to {pct(r['diff_hi'])}), "
                     f"p = {r['p']:.3f}")

    # ---------------- W: re-weight non-rare to the rare decisive-test mix
    xr = st.rows("rare", 1, "FULL")
    xn = st.rows("nonrare", 1, "FULL")
    mix_r = Counter(st.dtype(c) for _, _, c in xr)
    mix_n = Counter(st.dtype(c) for _, _, c in xn)
    wn = np.array([(mix_r[st.dtype(c)] / len(xr)) / (mix_n[st.dtype(c)] / len(xn)) for _, _, c in xn])
    Fr, Fn = f(xr), f(xn)
    Fn_w = np.column_stack([Fn, wn])
    wdrop = lambda x: float(((x[:, 1] - x[:, 0]) * x[:, 2]).sum() / x[:, 2].sum())  # noqa: E731
    d = boot_two(Fr, Fn_w, lambda x, y: drop(x) - wdrop(y), B, seed)
    S["reweight_test_type"] = {"drop_rare": drop(Fr), "drop_nonrare": drop(Fn), "drop_nonrare_w": wdrop(Fn_w),
                               "did_w": d["est"], "did_w_lo": d["lo"], "did_w_hi": d["hi"],
                               "mix_rare": dict(mix_r), "mix_nonrare": dict(mix_n)}
    L += ["", "## Re-weighting by decisive-test type", "",
          f"Non-rare cases re-weighted to the rare mix of decisive-test types ({dict(mix_r)} vs {dict(mix_n)}). "
          f"Rare drop {pct(drop(Fr))}; non-rare drop {pct(drop(Fn))} unweighted, {pct(wdrop(Fn_w))} re-weighted; "
          f"DiD re-weighted {ci_txt(d)}."]

    # ---------------- F5 (if coded)
    L += f5_tables(st, B, seed)

    (OUT / "summary.json").write_text(json.dumps(S, indent=1, default=float))
    (OUT / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# ------------------------------------------------------------------------------------------------ F5 coding
F5_ARMS = {"original": 0, "decisive removed": 1, "hard mode": 2}
CODES = ["same_family", "common_lookalike", "other_lookalike", "nonspecific", "unrelated"]
F5_PROMPT = """You are classifying a WRONG diagnosis given for a published clinical case. Use your medical knowledge.

Case as shown (history and findings):
{case}

Reference diagnosis: {gold}
Given first-choice diagnosis (judged wrong or incomplete): {answer}

Choose exactly one code:
- same_family: same disease, a subtype, parent category or closely related entity of the reference (a near miss).
- common_lookalike: a DIFFERENT disease, clearly more common than the reference, that plausibly explains the findings shown.
- other_lookalike: a DIFFERENT disease, not more common than the reference, that plausibly explains the findings shown.
- nonspecific: a syndrome, symptom or broad category rather than a specific disease (e.g. "vasculitis", "malignancy", "sepsis").
- unrelated: does not plausibly explain the findings shown.

Also judge whether the case as shown still contains enough information to reach the reference diagnosis
(enough_info: "yes", "partly" or "no").

Answer with JSON only: {{"code": "...", "enough_info": "...", "reason": "<= 20 words"}}"""


def case_text(c):
    return P.stem_text(c) + "\n\nFindings:\n" + P.numbered_findings(c)


def failure_items(st):
    items = []
    for n in SETS:
        for lab, idx in F5_ARMS.items():
            arm = SETS[n][idx]
            for s in SYSTEMS:
                for c in st.cases[n]:
                    cid = c["case_id"]
                    r = st.R.get((s, arm, "FULL", cid))
                    if not r or not r["dx"] or r["top1"]:
                        continue
                    shown = c if idx == 0 else st.pert.get((("dropkey", "noconfirm")[idx - 1], cid))
                    if shown is None:
                        continue
                    items.append({"key": r["response_id"], "set": n, "variant": lab, "system": s, "case_id": cid,
                                  "gold": c["gold"], "answer": r["dx"][0], "shown": shown,
                                  "verdict": (st.E.get(pair_key(cid, r["dx"][0])) or {}).get("judge", {}).get("majority")})
    return items


def code_failures(a):
    from raredx.clients import get_client
    st = Study()
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / "cache_failure_modes.jsonl"
    done = {r["key"] for r in iter_jsonl(cache)} if cache.exists() else set()
    items = [x for x in failure_items(st) if x["key"] not in done]
    print(f"{len(done)} cached, {len(items)} to code")
    if a.limit:
        items = items[:a.limit]
    sc = st.cfg.system("Generator")
    gen = get_client(sc["provider"], sc["model"], sc)
    lock, tok = threading.Lock(), Counter()

    def one(x):
        prompt = F5_PROMPT.format(case=case_text(x["shown"])[:6000], gold=x["gold"], answer=x["answer"])
        out = None
        for _ in range(3):
            try:
                conv = gen.conversation()
                t = conv._send(prompt)
                j = P.extract_json(t.text)
                tok.update(t.usage)
                if j and j.get("code") in CODES:
                    out = {"code": j["code"], "enough_info": j.get("enough_info"), "reason": j.get("reason")}
                    break
            except Exception as e:  # noqa: BLE001
                out = {"error": repr(e)[:200]}
        rec = {"key": x["key"], **(out or {"error": "unparsed"})}
        with lock:
            append_jsonl(cache, rec)

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        list(ex.map(one, items))
    cost = tok["input_tokens"] / 1e6 * sc["price_in_per_mtok"] + tok["output_tokens"] / 1e6 * sc["price_out_per_mtok"]
    print(f"coded {len(items)}; tokens {dict(tok)}; est cost ${cost:.2f}")


def f5_tables(st, B, seed):
    cache = OUT / "cache_failure_modes.jsonl"
    if not cache.exists():
        return ["", "## F5. Failure modes: not coded yet (run `code-failures`)."]
    codes = {r["key"]: r for r in iter_jsonl(cache) if r.get("code")}
    items = [dict(x, **codes[x["key"]]) for x in failure_items(st) if x["key"] in codes]
    for x in items:
        x.pop("shown")
    A.write_csv(OUT / "f5_coded_answers.csv", items)
    rows = []
    L = ["", "## F5. Why do non-rare cases end lower? Failure modes of wrong first choices", "",
         "Each wrong first choice (three models) coded by gpt-oss-120b with a fixed rubric (blinded to model). "
         "Share of wrong answers per code; difference = rare − non-rare share (case-level bootstrap).", ""]
    for v in F5_ARMS:
        hdr = f"### {v} (wrong first choices: " + ", ".join(
            f"{n} {sum(1 for x in items if x['set'] == n and x['variant'] == v)}" for n in SETS) + ")"
        L += [hdr, "", "| Code | Rare | Non-rare | Rare − non-rare (95% CI) |", "|---|---|---|---|"]
        for code in CODES + ["enough_info=no"]:
            per = {}
            for n in SETS:
                bycase = defaultdict(list)
                for x in items:
                    if x["set"] == n and x["variant"] == v:
                        hit = (x.get("enough_info") == "no") if code == "enough_info=no" else (x["code"] == code)
                        bycase[x["case_id"]].append(hit)
                per[n] = [np.array(h, float) for h in bycase.values()]
            share = lambda groups: np.concatenate(groups).mean() if groups else np.nan  # noqa: E731
            sr, sn = share(per["rare"]), share(per["nonrare"])
            rng = np.random.default_rng(seed)
            bs = []
            for _ in range(B):
                gr = [per["rare"][i] for i in rng.integers(0, len(per["rare"]), len(per["rare"]))]
                gn = [per["nonrare"][i] for i in rng.integers(0, len(per["nonrare"]), len(per["nonrare"]))]
                bs.append(share(gr) - share(gn))
            lo, hi = np.quantile(bs, [0.025, 0.975])
            rows.append({"variant": v, "code": code, "rare": sr, "nonrare": sn, "diff": sr - sn, "lo": lo, "hi": hi})
            L.append(f"| {code} | {pct(sr, 0)}% | {pct(sn, 0)}% | {pct(sr - sn)} ({pct(lo)} to {pct(hi)}) |")
        L.append("")
    A.write_csv(OUT / "f5_failure_modes.csv", rows)
    # agreement with the judge panel: same_family vs panel majority Partial
    pairs = [(x["code"] == "same_family", x["verdict"] == "Partial") for x in items if x["verdict"] in ("Partial", "Miss")]
    if pairs:
        agree = np.mean([a == b for a, b in pairs])
        L.append(f"Consistency check: 'same_family' code agrees with the judge panel's Partial/Miss majority on "
                 f"{100 * agree:.0f}% of {len(pairs)} answers.")
    return L


# ------------------------------------------------------------------------------------------------ sheets
def sheets(a):
    st = Study()
    d = OUT / "sheets"
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(st.cfg.seed + 15)

    # 1. human audit: 100 (case, answer) pairs, 50 panel splits + 50 unanimous, balanced over models and sets.
    pool = defaultdict(list)
    for (s, arm, cond, cid), r in st.R.items():
        if not r["dx"] or cid not in st.by_id:
            continue
        e = st.E.get(pair_key(cid, r["dx"][0])) or {}
        if e.get("auto") == "Match" or not e.get("judge"):
            continue
        n = "rare" if cid.startswith("RD-") else "nonrare"
        kind = "unanimous" if e["judge"].get("unanimous") else "split"
        pool[(kind, n, s)].append((cid, r["dx"][0], arm, cond, e["judge"].get("majority")))
    picks, seen = [], set()
    for kind in ("split", "unanimous"):
        cells = [(kind, n, s) for n in SETS for s in SYSTEMS]
        quota = {c: 50 // len(cells) for c in cells}
        for c in cells[: 50 - sum(quota.values())]:
            quota[c] += 1
        for c, q in quota.items():
            cand = [x for x in pool[c] if (x[0], x[1]) not in seen]
            for i in rng.permutation(len(cand))[:q]:
                x = cand[i]
                seen.add((x[0], x[1]))
                picks.append({"kind": kind, "set": c[1], "system": c[2], "case_id": x[0], "answer": x[1],
                              "arm": x[2], "condition": x[3], "panel": x[4]})
    order = rng.permutation(len(picks))
    sheet, key = [], []
    for i, j in enumerate(order, 1):
        p = picks[j]
        c = st.by_id[p["case_id"]]
        sheet.append({"item": f"A{i:03d}", "reference_diagnosis": c["gold"], "accepted_synonyms": "; ".join(c.get("synonyms", [])),
                      "candidate_diagnosis": p["answer"], "grade (Match/Partial/Miss)": "", "notes": ""})
        key.append({"item": f"A{i:03d}", **p})
    for grader in ("G1", "G2"):
        A.write_csv(d / f"audit_100_{grader}.csv", sheet)
    A.write_csv(d / "audit_100_KEY_do_not_share_with_graders.csv", key)

    # 2. hand check of atypical title flags (20) and 30 non-rare gold diagnoses (is it common?)
    flags = [c for c in st.cases["nonrare"] + st.cases["rare"] if st.atypical(c["case_id"])]
    unflag = [c for c in st.cases["nonrare"] if not st.atypical(c["case_id"])]
    sel = [flags[i] for i in rng.permutation(len(flags))[:15]] + [unflag[i] for i in rng.permutation(len(unflag))[:5]]
    A.write_csv(d / "check_title_flags_20.csv", [
        {"case_id": c["case_id"], "title": c.get("title", ""), "flag": int(st.atypical(c["case_id"])),
         "atypical presentation? (yes/no)": "", "notes": ""} for c in sel])
    nr = [st.cases["nonrare"][i] for i in rng.permutation(len(st.cases["nonrare"]))[:30]]
    A.write_csv(d / "check_nonrare_gold_30.csv", [
        {"case_id": c["case_id"], "gold": c["gold"], "title": c.get("title", ""),
         "prevalence class (common >1/2000 | uncommon | rare <1/2000)": "", "typical presentation? (yes/no)": "",
         "notes": ""} for c in nr])

    # 3. hand check of 30 F5 codes (if coded)
    cache = OUT / "cache_failure_modes.jsonl"
    if cache.exists():
        codes = {r["key"]: r for r in iter_jsonl(cache) if r.get("code")}
        items = [x for x in failure_items(st) if x["key"] in codes]
        sel = [items[i] for i in rng.permutation(len(items))[:30]]
        A.write_csv(d / "check_failure_codes_30.csv", [
            {"item": f"F{i:02d}", "reference_diagnosis": x["gold"], "given_answer": x["answer"],
             "case_shown": case_text(x["shown"])[:1500], "your code": "", "notes": ""} for i, x in enumerate(sel, 1)])
        A.write_csv(d / "check_failure_codes_30_KEY.csv", [
            {"item": f"F{i:02d}", "key": x["key"], "llm_code": codes[x["key"]]["code"]} for i, x in enumerate(sel, 1)])
    print("sheets ->", d)
    for p in sorted(d.iterdir()):
        print("  ", p.name)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["analyze", "code-failures", "sheets"])
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    {"analyze": analyze, "code-failures": code_failures, "sheets": sheets}[a.step](a)


if __name__ == "__main__":
    main()
