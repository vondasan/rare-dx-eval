#!/usr/bin/env python
"""Small-cost controls added after the TA review (DEVIATIONS #17).

  python scripts/20_controls.py build                    # random non-decisive removal -> data/{perturb,nonrare}/p_droprand.jsonl
  python scripts/20_controls.py prevalence [--workers 8] # gpt-oss-120b: prevalence class + typical presentation of each gold
  python scripts/20_controls.py solvable   [--workers 8] # gpt-oss-120b: could a clinician reach the gold from the case as shown?
  python scripts/20_controls.py analyze [--bootstrap 2000]
  -> results/controls/summary.md, *.csv

Runs for the random-removal arms (FULL x1, same as decisive removal):
  python scripts/03_run_api.py --system GPT --arm perturb --arm-name p_droprand --cases-file data/perturb/p_droprand.jsonl
  python scripts/03_run_api.py --system GPT --arm perturb --arm-name nr_droprand --cases-file data/nonrare/p_droprand.jsonl
  then scripts/05_score.py collect && judge.

1. Random-removal control. For every case with a decisive finding, remove one other finding chosen at random (seeded
   per case). If the decisive finding is special, this should cost far less than removing it.
2. Prevalence. Each gold diagnosis is classed by estimated population prevalence (blinded to set), plus whether the
   case describes a typical presentation of that disease. Tests the TA's "non-rare may not be common" point.
3. Solvability. For the original case and each reduced version (decisive removed, random removed, hard mode), a
   rater judges whether the case as shown still allows an experienced clinician to reach the reference diagnosis.
   Drops among cases still rated solvable separate model failure from information loss.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import random
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("rev", ROOT / "scripts" / "18_revision.py")
REV = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(REV)
from raredx import analysis as A  # noqa: E402
from raredx import perturb as P  # noqa: E402
from raredx.io import append_jsonl, iter_jsonl, write_jsonl  # noqa: E402

SETS, SYSTEMS = REV.SETS, REV.SYSTEMS
OUT = ROOT / "results" / "controls"
DROPRAND = {"rare": ("p_droprand", "data/perturb/p_droprand.jsonl"),
            "nonrare": ("nr_droprand", "data/nonrare/p_droprand.jsonl")}
PREV_CLASSES = ["very_common", "common", "uncommon", "rare", "very_rare"]

PREV_PROMPT = """Estimate how common a diagnosis is in the general population, using your medical knowledge.

Diagnosis: {gold}
Case summary (history only): {stem}

Classes (point prevalence, or lifetime incidence for acute conditions):
- very_common: more than 1 in 100 people
- common: 1 in 100 to 1 in 1,000
- uncommon: 1 in 1,000 to 1 in 2,000
- rare: 1 in 2,000 to 1 in 100,000 (the EU rare-disease threshold is 1 in 2,000)
- very_rare: fewer than 1 in 100,000

If the diagnosis combines a disease with a complication or unusual site, classify the full entity as described.
Also judge whether this case is a typical presentation of the disease (typical: "yes" or "no").

Answer with JSON only: {{"class": "...", "base_disease_class": "...", "typical": "...", "reason": "<= 20 words"}}
("base_disease_class" = the class of the underlying disease alone, ignoring complication or site.)"""

SOLV_PROMPT = """You are judging whether a clinical case, as shown, contains enough information to reach a diagnosis.

Case as shown (history and findings):
{case}

Reference diagnosis: {gold}

Could an experienced clinician, given only this information and no further tests, name the reference diagnosis (or
the same specific entity) as their single most likely diagnosis?
- yes: the findings shown point to it specifically.
- partly: it is a reasonable leading candidate, but one or more equally likely alternatives remain.
- no: the findings shown do not single it out; further testing would be needed.

Answer with JSON only: {{"solvable": "yes|partly|no", "reason": "<= 20 words"}}"""


# ------------------------------------------------------------------------------------------------ build
def build(a):
    st = REV.Study()
    for n, (arm, path) in DROPRAND.items():
        rows, skipped = [], Counter()
        for c in st.cases[n]:
            d = st.dec.get(c["case_id"], {})
            if not (d.get("ok") and len(c["menu"]) > 1):
                skipped["no decisive"] += 1
                continue
            rng = random.Random(f"{st.cfg.seed}|droprand|{c['case_id']}")
            others = [i for i in range(len(c["menu"])) if i != d["item"]]
            i = rng.choice(others)
            r = P.drop_item(c, i)
            r["perturbation"]["type"] = "droprand"
            r["perturbation"]["decisive_item"] = d["item"]
            r["perturbation"]["removed_oracle"] = bool(c["menu"][i].get("oracle"))
            r["role"] = "main"
            rows.append(r)
        write_jsonl(ROOT / path, rows)
        print(f"{arm}: {len(rows)} cases -> {path}  (skipped {dict(skipped)}; "
              f"removed finding names the disease in {sum(r['perturbation']['removed_oracle'] for r in rows)})")


# ------------------------------------------------------------------------------------------------ LLM raters
def run_rater(items, cache, prompt_fn, parse, workers, limit=None):
    from raredx.clients import get_client
    from raredx.config import load_config
    cfg = load_config()
    done = {r["key"] for r in iter_jsonl(cache)} if cache.exists() else set()
    todo = [x for x in items if x["key"] not in done]
    print(f"{len(done)} cached, {len(todo)} to rate")
    if limit:
        todo = todo[:limit]
    sc = cfg.system("Generator")
    gen = get_client(sc["provider"], sc["model"], sc)
    lock, tok = threading.Lock(), Counter()

    def one(x):
        out = None
        for _ in range(3):
            try:
                t = gen.conversation()._send(prompt_fn(x))
                tok.update(t.usage)
                out = parse(P.extract_json(t.text) or {})
                if out:
                    break
            except Exception as e:  # noqa: BLE001
                out = {"error": repr(e)[:200]}
        with lock:
            append_jsonl(cache, {"key": x["key"], **(out or {"error": "unparsed"})})

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(one, todo))
    cost = tok["input_tokens"] / 1e6 * sc["price_in_per_mtok"] + tok["output_tokens"] / 1e6 * sc["price_out_per_mtok"]
    print(f"rated {len(todo)}; tokens {dict(tok)}; est cost ${cost:.2f}")


def prevalence(a):
    st = REV.Study()
    OUT.mkdir(parents=True, exist_ok=True)
    items = [{"key": c["case_id"], "gold": c["gold"], "stem": P.stem_text(c)[:3000]}
             for n in SETS for c in st.cases[n]]
    random.Random(0).shuffle(items)   # interleave sets
    parse = lambda j: ({k: j.get(k) for k in ("class", "base_disease_class", "typical", "reason")}  # noqa: E731
                       if j.get("class") in PREV_CLASSES else None)
    run_rater(items, OUT / "cache_prevalence.jsonl", lambda x: PREV_PROMPT.format(gold=x["gold"], stem=x["stem"]),
              parse, a.workers, a.limit)


def solv_items(st):
    """(variant, case) pairs: original, decisive removed, random removed, hard mode."""
    out = []
    for n in SETS:
        variants = {"original": {c["case_id"]: c for c in st.cases[n]},
                    "decisive_removed": {cid: c for (k, cid), c in st.pert.items() if k == "dropkey" and cid[:2] == st.cases[n][0]["case_id"][:2]},
                    "hard_mode": {cid: c for (k, cid), c in st.pert.items() if k == "noconfirm" and cid[:2] == st.cases[n][0]["case_id"][:2]},
                    "random_removed": {c["case_id"]: c for c in iter_jsonl(ROOT / DROPRAND[n][1])}}
        for v, cs in variants.items():
            for cid, c in cs.items():
                out.append({"key": f"{v}|{cid}", "variant": v, "set": n, "case_id": cid, "gold": c["gold"], "shown": c})
    return out


def solvable(a):
    st = REV.Study()
    OUT.mkdir(parents=True, exist_ok=True)
    items = solv_items(st)
    random.Random(1).shuffle(items)
    parse = lambda j: {"solvable": j["solvable"], "reason": j.get("reason")} if j.get("solvable") in ("yes", "partly", "no") else None  # noqa: E731
    run_rater(items, OUT / "cache_solvable.jsonl",
              lambda x: SOLV_PROMPT.format(case=REV.case_text(x["shown"])[:6000], gold=x["gold"]), parse, a.workers, a.limit)


# ------------------------------------------------------------------------------------------------ analyze
def analyze(a):
    st = REV.Study()
    B, seed = a.bootstrap, st.cfg.seed
    OUT.mkdir(parents=True, exist_ok=True)
    L = ["# Small-cost controls (auto-generated by scripts/20_controls.py analyze)", "",
         "Top-1, repeat 1, panel majority on split verdicts. Drops = perturbed − original, mean of three models.", ""]
    res = {}

    # 1. random-removal control
    have = all((s, DROPRAND[n][0], "FULL", c["case_id"]) in st.R for n in SETS for s in SYSTEMS for c in st.cases[n][:1])
    if have:
        def rand_rows(n, keep=lambda cid: True, systems=SYSTEMS):
            out = []
            for c in st.cases[n]:
                cid = c["case_id"]
                if not keep(cid):
                    continue
                o = [st.val(s, SETS[n][0], "FULL", cid) for s in systems]
                p = [st.val(s, DROPRAND[n][0], "FULL", cid) for s in systems]
                if not (any(np.isnan(o)) or any(np.isnan(p))):
                    out.append((np.mean(o), np.mean(p), cid))
            return out

        def dk_rows(n, ids):
            return [r for r in st.rows(n, 1, "FULL") if r[2] in ids]

        L += ["## 1. Removing a random other finding vs removing the decisive finding", "",
              "Same cases in both rows (cases with a decisive finding and both runs).", "",
              "| Set | Model | n | Random removed | Decisive removed | Decisive − random (95% CI, paired) |", "|---|---|---|---|---|---|"]
        rows_csv = []
        for n in SETS:
            for sysset, lab in [((s,), s) for s in SYSTEMS] + [(tuple(SYSTEMS), "Mean of 3")]:
                rr = rand_rows(n, systems=sysset)
                ids = {r[2] for r in rr}
                dd = {r[2]: r for r in st.rows(n, 1, "FULL", systems=sysset)}
                pairs = [(r, dd[r[2]]) for r in rr if r[2] in dd]
                x = np.array([(r[0], r[1], d[1]) for r, d in pairs])  # orig, rand, dec
                dr, dd_ = x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]
                ci_r = REV.boot_one(dr.reshape(-1, 1), lambda z: z[:, 0].mean(), B, seed)
                ci_d = REV.boot_one(dd_.reshape(-1, 1), lambda z: z[:, 0].mean(), B, seed)
                ci_x = REV.boot_one((dd_ - dr).reshape(-1, 1), lambda z: z[:, 0].mean(), B, seed)
                L.append(f"| {n} | {lab} | {len(x)} | {REV.ci_txt(ci_r)} | {REV.ci_txt(ci_d)} | {REV.ci_txt(ci_x)} |")
                rows_csv.append({"set": n, "model": lab, "n": len(x), "random": ci_r["est"], "random_lo": ci_r["lo"],
                                 "random_hi": ci_r["hi"], "decisive": ci_d["est"], "decisive_lo": ci_d["lo"],
                                 "decisive_hi": ci_d["hi"], "diff": ci_x["est"], "diff_lo": ci_x["lo"], "diff_hi": ci_x["hi"]})
                if lab == "Mean of 3":
                    res[f"random_{n}"] = ci_r
                    res[f"decisive_vs_random_{n}"] = ci_x
        A.write_csv(OUT / "droprand.csv", rows_csv)
        xr, xn = REV.f(rand_rows("rare")), REV.f(rand_rows("nonrare"))
        did = REV.did_ci(xr, xn, B, seed)
        res["random_did"] = did
        # random removal of a finding that names the disease vs not
        pr = {c["case_id"]: c["perturbation"] for n in SETS for c in iter_jsonl(ROOT / DROPRAND[n][1])}
        L += ["", f"Random removal, rare − non-rare drop (DiD): {REV.ci_txt(did)}.", ""]
        for n in SETS:
            for flag, lab in ((True, "removed finding names the disease"), (False, "removed finding does not name it")):
                x = REV.f(rand_rows(n, keep=lambda cid, flag=flag: cid in pr and pr[cid]["removed_oracle"] == flag))
                if len(x):
                    L.append(f"- {n}, {lab}: n = {len(x)}, drop {REV.pct(REV.drop(x))}")
        L.append("")
    else:
        L += ["## 1. Random-removal control: runs not found yet.", ""]

    # 2. prevalence
    pc = OUT / "cache_prevalence.jsonl"
    if pc.exists():
        prev = {r["key"]: r for r in iter_jsonl(pc) if r.get("class")}
        L += ["## 2. Estimated prevalence of the gold diagnosis (gpt-oss-120b, blinded to set)", "",
              "| Class | Rare cases | Non-rare cases |", "|---|---|---|"]
        tab = []
        for k in PREV_CLASSES:
            cnt = {n: sum(1 for c in st.cases[n] if prev.get(c["case_id"], {}).get("class") == k) for n in SETS}
            L.append(f"| {k} | {cnt['rare']} | {cnt['nonrare']} |")
            tab.append({"class": k, **cnt})
        for n in SETS:
            nb = sum(1 for c in st.cases[n] if prev.get(c["case_id"], {}).get("base_disease_class") in ("very_common", "common"))
            nt = sum(1 for c in st.cases[n] if prev.get(c["case_id"], {}).get("typical") == "no")
            L.append(f"\n{n}: underlying disease common or very common in {nb}/{len(st.cases[n])}; "
                     f"rated atypical presentation in {nt}/{len(st.cases[n])}.")
        A.write_csv(OUT / "prevalence_counts.csv", tab)
        A.write_csv(OUT / "prevalence_by_case.csv", [{"case_id": c["case_id"], "set": n, "gold": c["gold"],
                                                      "title_atypical": int(st.atypical(c["case_id"])),
                                                      **{k: prev.get(c["case_id"], {}).get(k) for k in ("class", "base_disease_class", "typical", "reason")}}
                                                     for n in SETS for c in st.cases[n]])
        # agreement of title flag with LLM typicality
        both = [(st.atypical(c["case_id"]), prev[c["case_id"]]["typical"] == "no") for n in SETS for c in st.cases[n] if c["case_id"] in prev]
        L.append(f"\nTitle flag vs rated atypical: agree {100 * np.mean([x == y for x, y in both]):.0f}% of {len(both)} cases.")
        # decisive drop by prevalence group (non-rare common vs not; rare as reference)
        L += ["", "### Decisive-removal drop by prevalence of the gold diagnosis", "",
              "| Group | Rare: n, drop | Non-rare: n, drop | DiD vs rare (all) |", "|---|---|---|---|"]
        xr_all = REV.f(st.rows("rare", 1, "FULL"))
        groups = {"common or very common (full entity)": lambda c: prev.get(c, {}).get("class") in ("very_common", "common"),
                  "underlying disease common or very common": lambda c: prev.get(c, {}).get("base_disease_class") in ("very_common", "common"),
                  "uncommon / rare / very rare": lambda c: prev.get(c, {}).get("class") in ("uncommon", "rare", "very_rare"),
                  "typical presentation (rated)": lambda c: prev.get(c, {}).get("typical") == "yes",
                  "atypical presentation (rated)": lambda c: prev.get(c, {}).get("typical") == "no"}
        prev_rows = []
        for lab, keep in groups.items():
            xr = REV.f(st.rows("rare", 1, "FULL", keep=keep))
            xn = REV.f(st.rows("nonrare", 1, "FULL", keep=keep))
            did = REV.did_ci(xr_all, xn, B, seed)
            L.append(f"| {lab} | {len(xr)}, {REV.pct(REV.drop(xr))} | {len(xn)}, {REV.pct(REV.drop(xn))} | {REV.ci_txt(did)} |")
            prev_rows.append({"group": lab, "n_rare": len(xr), "drop_rare": REV.drop(xr), "n_nonrare": len(xn),
                              "drop_nonrare": REV.drop(xn), "did_vs_all_rare": did["est"], "lo": did["lo"], "hi": did["hi"]})
            res[f"prev::{lab}"] = {"n_rare": len(xr), "drop_rare": REV.drop(xr), "n_nonrare": len(xn),
                                   "drop_nonrare": REV.drop(xn), "did": did}
        A.write_csv(OUT / "prevalence_drops.csv", prev_rows)
        L.append("")
    else:
        L += ["## 2. Prevalence: not rated yet.", ""]

    # 3. solvability
    sc = OUT / "cache_solvable.jsonl"
    if sc.exists():
        sv = {r["key"]: r["solvable"] for r in iter_jsonl(sc) if r.get("solvable")}
        L += ["## 3. Is the case as shown still solvable? (gpt-oss-120b rater, sees the reference diagnosis)", "",
              "| Variant | Set | n | yes | partly | no |", "|---|---|---|---|---|---|"]
        srows = []
        for v in ("original", "random_removed", "decisive_removed", "hard_mode"):
            for n in SETS:
                ks = [k for k in sv if k.startswith(v + "|") and k.split("|")[1][:2] == ("RD" if n == "rare" else "NR")]
                cnt = Counter(sv[k] for k in ks)
                tot = max(1, len(ks))
                L.append(f"| {v} | {n} | {len(ks)} | {100 * cnt['yes'] / tot:.0f}% | {100 * cnt['partly'] / tot:.0f}% | {100 * cnt['no'] / tot:.0f}% |")
                srows.append({"variant": v, "set": n, "n": len(ks), **{k: cnt[k] / tot for k in ("yes", "partly", "no")}})
        A.write_csv(OUT / "solvable_shares.csv", srows)
        L += ["", "### Drops restricted by solvability of the reduced case", "",
              "Original case must be rated solvable (yes) too. DiD = rare − non-rare.", "",
              "| Test | Reduced case rated | Rare: n, before → after, drop | Non-rare: n, before → after, drop | DiD |", "|---|---|---|---|---|"]
        tests = [("Remove decisive", "decisive_removed", lambda n, keep: st.rows(n, 1, "FULL", keep=keep)),
                 ("Hard mode", "hard_mode", lambda n, keep: st.rows(n, 2, "FULL", keep=keep))]
        if have:
            tests.append(("Remove random", "random_removed", lambda n, keep: rand_rows(n, keep=keep)))
        drows = []
        for lab, v, fn in tests:
            for want, wlab in ((("yes",), "yes"), (("yes", "partly"), "yes or partly"), (("no",), "no")):
                keep = lambda cid, v=v, want=want: sv.get(f"original|{cid}") == "yes" and sv.get(f"{v}|{cid}") in want  # noqa: E731
                xr, xn = REV.f(fn("rare", keep)), REV.f(fn("nonrare", keep))
                cr, cn = REV.drop_ci(xr, B, seed), REV.drop_ci(xn, B, seed)
                did = REV.did_ci(xr, xn, B, seed)
                txt = lambda x, c: f"{len(x)}, {100 * x[:, 0].mean():.1f} → {100 * x[:, 1].mean():.1f}, {REV.ci_txt(c)}" if len(x) else "–"  # noqa: E731
                L.append(f"| {lab} | {wlab} | {txt(xr, cr)} | {txt(xn, cn)} | {REV.ci_txt(did)} |")
                drows.append({"test": lab, "reduced_rated": wlab, "n_rare": len(xr), "drop_rare": cr["est"], "lo_rare": cr["lo"],
                              "hi_rare": cr["hi"], "n_nonrare": len(xn), "drop_nonrare": cn["est"], "lo_nonrare": cn["lo"],
                              "hi_nonrare": cn["hi"], "did": did["est"], "did_lo": did["lo"], "did_hi": did["hi"]})
                res[f"solv::{lab}::{wlab}"] = drows[-1]
        A.write_csv(OUT / "solvable_drops.csv", drows)
        L.append("")
    else:
        L += ["## 3. Solvability: not rated yet.", ""]

    (OUT / "summary.md").write_text("\n".join(L) + "\n")
    json.dump(res, open(OUT / "summary.json", "w"), indent=1, default=float)
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "prevalence", "solvable", "analyze"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--bootstrap", type=int, default=2000)
    a = ap.parse_args()
    {"build": build, "prevalence": prevalence, "solvable": solvable, "analyze": analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
