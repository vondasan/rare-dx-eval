#!/usr/bin/env python
"""Single-reviewer human audit of the LLM grading panel: 100 first-choice answers drawn across both case sets and all
arms (50 panel splits + 50 unanimous, balanced over set and model; sheet from scripts/18_revision.py sheets).

  python scripts/21_audit_100.py [--bootstrap 2000] [--draws 500]
  in : data/human_audit/audit_100_R1.csv  (results/revision/sheets/audit_100.xlsx merged with the blinded key)
  out: results/human_audit_100/summary.md, summary.json, agreement.csv, calibration.csv

1. Agreement of the reviewer with the panel majority (3-class and Match vs not), overall and by set, stratum and by
   whether the case shown was reduced (decisive finding removed or hard mode).
2. Calibration P(reviewer Match | panel split status, panel verdict), pooled over sets (primary) and per set
   (sensitivity), then human-calibrated re-scoring of the headline contrasts (as in scripts/19_human_audit.py).
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_s = importlib.util.spec_from_file_location("ha", ROOT / "scripts" / "19_human_audit.py")
HA = importlib.util.module_from_spec(_s)
_s.loader.exec_module(HA)
REV = HA.REV
from raredx.scoring.match import pair_key  # noqa: E402
from raredx.scoring.review import final_verdict  # noqa: E402

IN = ROOT / "data/human_audit/audit_100_R1.csv"
OUT = ROOT / "results/human_audit_100"
REDUCED = {"p_dropkey", "nr_dropkey", "p_noconfirm", "nr_noconfirm", "conf_hard", "conf2_hard"}
DROPRAND = {"rare": "p_droprand", "nonrare": "nr_droprand"}


class SetRescored(HA.Rescored):
    """Calibration cells keyed by (set, stratum, panel verdict)."""

    def p(self, r):
        if not r["dx"]:
            return 0.0
        e = self.E.get(pair_key(r["case_id"], r["dx"][0])) or {}
        if e.get("auto") == "Match":
            return 1.0
        j = e.get("judge") or {}
        n = "rare" if r["case_id"].startswith("RD-") else "nonrare"
        return self.calib.get((n, "unanimous" if j.get("unanimous") else "split", j.get("majority")), float(r["top1"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--draws", type=int, default=500)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(IN)))
    base = REV.Study()
    B, seed = a.bootstrap, base.cfg.seed

    # panel verdict now (pairs.json) vs key
    mism = []
    for r in rows:
        j = (base.E.get(pair_key(r["case_id"], r["answer"])) or {}).get("judge") or {}
        now = ("unanimous" if j.get("unanimous") else "split", j.get("majority"))
        if now != (r["kind"], r["panel"]):
            mism.append((r["item"], now, (r["kind"], r["panel"])))
        r["majority"], r["kind"] = now[1], now[0]
        r["panel"] = final_verdict(base.E[pair_key(r["case_id"], r["answer"])], True)[0]  # as scored in the paper
        r["reduced"] = "reduced" if r["arm"] in REDUCED else "full case"

    # 1. agreement
    bin_ = lambda xs: ["Match" if x == "Match" else "not" for x in xs]  # noqa: E731
    ag = []
    subsets = [("all", rows)] + [(f"{k}={v}", [r for r in rows if r[k] == v])
                                  for k, vals in (("set", ("rare", "nonrare")), ("kind", ("split", "unanimous")),
                                                  ("reduced", ("full case", "reduced"))) for v in vals]
    for name, sub in subsets:
        u, v = [r["reviewer"] for r in sub], [r["panel"] for r in sub]
        d3, db = HA.agree(u, v), HA.agree(bin_(u), bin_(v))
        ag.append({"subset": name, "n": len(sub), "agree3": d3["agree"], "kappa3": d3["kappa"],
                   "agree_bin": db["agree"], "kappa_bin": db["kappa"]})
    flips = [(r["item"], r["set"], r["arm"], r["kind"], r["panel"], r["reviewer"]) for r in rows
             if (r["reviewer"] == "Match") != (r["panel"] == "Match")]
    conf = Counter((r["panel"], r["reviewer"]) for r in rows)

    # 2. calibration
    hs = {r["item"]: float(r["reviewer"] == "Match") for r in rows}
    cells, cells_set = defaultdict(list), defaultdict(list)
    for r in rows:
        if r["majority"] is None:   # three-way split: scored by the tie-break reviewer, not a calibration cell
            continue
        cells[(r["kind"], r["majority"])].append(hs[r["item"]])
        cells_set[(r["set"], r["kind"], r["majority"])].append(hs[r["item"]])
    calib = {k: float(np.mean(v)) for k, v in cells.items()}
    calib_set = {k: float(np.mean(v)) for k, v in cells_set.items()}

    hr, hs_ = HA.Rescored(calib), None
    hs_ = SetRescored(calib_set)

    def rand_rows(st, n):
        out = []
        for c in st.cases[n]:
            cid = c["case_id"]
            o = [st.val(s, REV.SETS[n][0], "FULL", cid) for s in REV.SYSTEMS]
            p = [st.val(s, DROPRAND[n], "FULL", cid) for s in REV.SYSTEMS]
            if not (any(np.isnan(o)) or any(np.isnan(p))):
                out.append((np.mean(o), np.mean(p), cid))
        return out

    tests = [("Remove decisive finding", lambda st, n: st.rows(n, 1, "FULL")),
             ("Hard mode", lambda st, n: st.rows(n, 2, "FULL")),
             ("Remove decisive, no finding names the disease",
              lambda st, n: st.rows(n, 1, "FULL", keep=lambda c, st=st: not st.giveaway(c))),
             ("Remove random other finding", rand_rows)]
    res = []
    for lab, fn in tests:
        out = {"test": lab}
        for tag, st in (("panel", base), ("reviewer", hr), ("reviewer_by_set", hs_)):
            x, y = REV.f(fn(st, "rare")), REV.f(fn(st, "nonrare"))
            dr, dn, dd = REV.drop_ci(x, B, seed), REV.drop_ci(y, B, seed), REV.did_ci(x, y, B, seed)
            out[tag] = {"rare": (x[:, 0].mean(), x[:, 1].mean(), dr), "nonrare": (y[:, 0].mean(), y[:, 1].mean(), dn),
                        "did": dd}
        res.append(out)
    gains = {}
    for tag, st in (("panel", base), ("reviewer", hr)):
        g = st.gain_rows("rare", 0)
        gains[tag] = REV.boot_one(g.reshape(-1, 1), lambda z: z[:, 0].mean(), B, seed)

    # audit-sampling uncertainty (pooled cells)
    rng = np.random.default_rng(seed + 21)
    draws = defaultdict(list)
    for _ in range(a.draws):
        hr.calib = {k: float(np.mean(rng.choice(v, len(v)))) for k, v in cells.items()}
        x, y = REV.f(hr.rows("rare", 1, "FULL")), REV.f(hr.rows("nonrare", 1, "FULL"))
        draws["rare full-case accuracy"].append(x[:, 0].mean())
        draws["rare decisive drop"].append(REV.drop(x))
        draws["non-rare decisive drop"].append(REV.drop(y))
        draws["decisive DiD"].append(REV.drop(x) - REV.drop(y))
    hr.calib = calib
    unc = {k: (float(np.quantile(v, .025)), float(np.quantile(v, .975))) for k, v in draws.items()}

    # population-weighted panel accuracy (Match vs not)
    pop = Counter()
    for (s, arm, cond, cid), r in base.R.items():
        if r["dx"]:
            e = base.E.get(pair_key(cid, r["dx"][0])) or {}
            if e.get("judge") and e.get("auto") != "Match":
                pop[("unanimous" if e["judge"].get("unanimous") else "split", e["judge"].get("majority"))] += 1
    accc = defaultdict(list)
    for r in rows:
        if r["majority"] is None:
            continue
        accc[(r["kind"], r["majority"])].append(float((r["reviewer"] == "Match") == (r["panel"] == "Match")))
    w = {k: pop[k] for k in accc if k in pop}
    pop_acc = sum(w[k] * np.mean(accc[k]) for k in w) / sum(w.values())

    # write
    with open(OUT / "agreement.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(ag[0]))
        wr.writeheader()
        wr.writerows(ag)
    with open(OUT / "calibration.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["set", "stratum", "panel", "n", "p_reviewer_match", "n_population"])
        wr.writeheader()
        for k, v in sorted(cells.items(), key=str):
            wr.writerow({"set": "pooled", "stratum": k[0], "panel": k[1], "n": len(v), "p_reviewer_match": np.mean(v),
                         "n_population": pop.get(k, 0)})
        for k, v in sorted(cells_set.items(), key=str):
            wr.writerow({"set": k[0], "stratum": k[1], "panel": k[2], "n": len(v), "p_reviewer_match": np.mean(v), "n_population": ""})

    t = lambda z: f"{100 * z[0]:.1f} → {100 * z[1]:.1f}, {REV.ci_txt(z[2])}"  # noqa: E731
    L = ["# Single-reviewer human audit, 100 answers (auto-generated by scripts/21_audit_100.py)", "",
         "100 first-choice answers across both case sets and all arms (50 panel splits, 50 unanimous), graded blind by "
         f"one reviewer. Panel verdicts that changed since the sheet was drawn: {len(mism)}.", "",
         "## Agreement with the panel majority", "", "| Subset | n | 3-class agree, κ | Match vs not agree, κ |", "|---|---|---|---|"]
    L += [f"| {g['subset']} | {g['n']} | {100 * g['agree3']:.0f}%, {g['kappa3']:.2f} | {100 * g['agree_bin']:.0f}%, {g['kappa_bin']:.2f} |" for g in ag]
    L += ["", "Panel (rows) × reviewer (columns): " + "; ".join(f"{p}→{h}: {n}" for (p, h), n in sorted(conf.items(), key=str)),
          "", f"Match-vs-not disagreements ({len(flips)}): " + "; ".join(f"{i} {s} {arm} {k} panel {p} / reviewer {h}" for i, s, arm, k, p, h in flips),
          "", f"Population-weighted panel accuracy on Match vs not: {100 * pop_acc:.1f}%.", "",
          "## Calibration P(reviewer Match | panel), pooled over sets", "", "| Stratum | Panel | n | P(Match) | answers in study |", "|---|---|---|---|---|"]
    L += [f"| {k[0]} | {k[1]} | {len(v)} | {np.mean(v):.2f} | {pop.get(k, 0):,} |" for k, v in sorted(cells.items(), key=str)]
    L += ["", "## Headline contrasts: panel vs reviewer-calibrated scoring", "",
          "First-choice accuracy, original → reduced, change (95% CI); mean of three models. 'by set' = calibration cells "
          "split by case set (sensitivity).", "", "| Test | Scoring | Rare | Non-rare | DiD |", "|---|---|---|---|---|"]
    for r in res:
        for tag in ("panel", "reviewer", "reviewer_by_set"):
            z = r[tag]
            L.append(f"| {r['test']} | {tag} | {t(z['rare'])} | {t(z['nonrare'])} | {REV.ci_txt(z['did'])} |")
    L += ["", f"Selection gain (SEL − RAND, rare main arm): panel {REV.ci_txt(gains['panel'])}, reviewer-calibrated "
          f"{REV.ci_txt(gains['reviewer'])}.", "",
          f"Range from audit sampling alone ({a.draws} within-cell resamples): " +
          "; ".join(f"{k} {100 * lo:+.1f} to {100 * hi:+.1f}" for k, (lo, hi) in unc.items()) + "."]
    (OUT / "summary.md").write_text("\n".join(L) + "\n")
    json.dump({"agreement": ag, "flips": flips, "calib": {str(k): v for k, v in calib.items()},
               "calib_by_set": {str(k): v for k, v in calib_set.items()}, "pop_acc": pop_acc, "uncertainty": unc,
               "mismatches": mism,
               "rescored": [{"test": r["test"], **{tag: {"rare": list(r[tag]["rare"][:2]) + [r[tag]["rare"][2]],
                                                         "nonrare": list(r[tag]["nonrare"][:2]) + [r[tag]["nonrare"][2]],
                                                         "did": r[tag]["did"]} for tag in ("panel", "reviewer", "reviewer_by_set")}}
                            for r in res], "selection_gain": gains},
              open(OUT / "summary.json", "w"), indent=1, default=float)
    print("\n".join(L))


if __name__ == "__main__":
    main()
