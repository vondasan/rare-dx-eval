#!/usr/bin/env python
"""Human audit of LLM-panel grading (50 rare main-arm answers, 25 panel splits + 25 unanimous; two blinded graders).

  python scripts/19_human_audit.py [--bootstrap 2000]
  in : data/human_audit/audit_50_grades.csv  (exported from data/human_audit/BMIF 202 Human Audit.xlsx)
  out: results/human_audit/summary.md, summary.json, agreement.csv, calibration.csv, rescored.csv

1. Agreement: grader vs grader, each grader vs panel majority (3-class and binary Match vs not; Partial = wrong).
2. Calibration: P(human says Match | panel stratum, panel verdict), human = mean of the two graders (0, 0.5, 1).
3. Re-scoring: every judged first-choice answer gets that probability instead of the panel's 0/1 (synonym
   auto-matches stay 1); the headline contrasts are recomputed. The audit drew only rare main-arm answers, so applying
   the calibration to perturbed arms and non-rare cases assumes the panel errs the same way there.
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
_spec = importlib.util.spec_from_file_location("rev", ROOT / "scripts" / "18_revision.py")
REV = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(REV)
from raredx.scoring.match import pair_key  # noqa: E402
from raredx.stats import cohen_kappa  # noqa: E402

IN = ROOT / "data/human_audit/audit_50_grades.csv"
OUT = ROOT / "results/human_audit"
G = ("Match", "Partial", "Miss")


def agree(a, b):
    a, b = list(a), list(b)
    return {"n": len(a), "agree": float(np.mean([x == y for x, y in zip(a, b)])), "kappa": cohen_kappa(a, b)}


class Rescored(REV.Study):
    """Study whose top-1 value is P(human Match) for judged answers."""

    def __init__(self, calib):
        super().__init__()
        self.calib = calib

    def p(self, r):
        if not r["dx"]:
            return 0.0
        e = self.E.get(pair_key(r["case_id"], r["dx"][0])) or {}
        if e.get("auto") == "Match":
            return 1.0
        j = e.get("judge") or {}
        cell = ("unanimous" if j.get("unanimous") else "split", j.get("majority"))
        return self.calib.get(cell, float(r["top1"]))

    def val(self, s, arm, cond, cid):
        r = self.R.get((s, arm, cond, cid))
        return np.nan if r is None else self.p(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--draws", type=int, default=500)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(IN)))
    base = REV.Study()

    # sanity: key matches current panel verdicts
    mism = []
    from raredx.study import load_results
    allrec = {r["response_id"]: r for r in load_results(ROOT / "results")}
    for r in rows:
        rec = allrec[r["response_id"]]
        if rec["dx"][0].strip() != r["answer"].strip():
            mism.append((r["item"], "answer differs", rec["dx"][0][:60]))
        e = base.E.get(pair_key(r["case_id"], r["answer"])) or {}
        j = e.get("judge") or {}
        now = ("unanimous" if j.get("unanimous") else "split", j.get("majority"))
        if now != (r["stratum"], r["panel"]):
            mism.append((r["item"], now, (r["stratum"], r["panel"])))

    # 1. agreement
    bin_ = lambda xs: ["Match" if x == "Match" else "not" for x in xs]  # noqa: E731
    g1, g2, pn = [r["g1"] for r in rows], [r["g2"] for r in rows], [r["panel"] for r in rows]
    cons = [x if x == y else None for x, y in zip(g1, g2)]
    ag = []
    for name, sub in (("all", rows), ("split", [r for r in rows if r["stratum"] == "split"]),
                      ("unanimous", [r for r in rows if r["stratum"] == "unanimous"])):
        x1, x2, xp = [r["g1"] for r in sub], [r["g2"] for r in sub], [r["panel"] for r in sub]
        cc = [(r["g1"], r["panel"]) for r in sub if r["g1"] == r["g2"]]
        for lab, (u, v) in {"G1 vs G2": (x1, x2), "G1 vs panel": (x1, xp), "G2 vs panel": (x2, xp),
                            "Human consensus vs panel": ([c[0] for c in cc], [c[1] for c in cc])}.items():
            for scale, f in (("3-class", lambda z: z), ("binary", bin_)):
                d = agree(f(u), f(v))
                ag.append({"subset": name, "comparison": lab, "scale": scale, **d})

    # 2. calibration: human score = mean of graders' binary Match
    hs = {r["item"]: (int(r["g1"] == "Match") + int(r["g2"] == "Match")) / 2 for r in rows}
    cells = defaultdict(list)
    for r in rows:
        cells[(r["stratum"], r["panel"])].append(hs[r["item"]])
    calib = {k: float(np.mean(v)) for k, v in cells.items()}
    cal_rows = [{"stratum": k[0], "panel": k[1], "n": len(v), "p_human_match": np.mean(v)} for k, v in sorted(cells.items())]

    # panel binary errors vs human consensus (both graders agree on binary)
    flips = []
    for r in rows:
        b1, b2, bp = r["g1"] == "Match", r["g2"] == "Match", r["panel"] == "Match"
        if b1 == b2 and b1 != bp:
            flips.append((r["item"], r["stratum"], r["condition"], "panel Match -> human not" if bp else "panel not -> human Match"))
    disagree_bin = sum((r["g1"] == "Match") != (r["g2"] == "Match") for r in rows)

    # how prevalent is each cell among all judged first-choice answers (all arms), for the weighted panel accuracy
    prev = Counter()
    for (s, arm, cond, cid), r in base.R.items():
        if not r["dx"]:
            continue
        e = base.E.get(pair_key(cid, r["dx"][0])) or {}
        if e.get("auto") == "Match" or not e.get("judge"):
            continue
        j = e["judge"]
        prev[("unanimous" if j.get("unanimous") else "split", j.get("majority"))] += 1
    tot = sum(prev.values())
    # estimated binary accuracy of the panel on the population of judged answers
    acc_cell = defaultdict(list)
    for r in rows:
        bp = r["panel"] == "Match"
        acc_cell[(r["stratum"], r["panel"])].append(((r["g1"] == "Match") == bp) * .5 + ((r["g2"] == "Match") == bp) * .5)
    pop_acc = sum(prev[k] / tot * np.mean(v) for k, v in acc_cell.items() if k in prev) / \
        sum(prev[k] / tot for k in acc_cell if k in prev)

    # 3. re-score headline contrasts
    hr = Rescored(calib)
    B, seed = a.bootstrap, base.cfg.seed
    res = []

    def cmp(label, rows_fn, did=False):
        out = {"test": label}
        for tag, st in (("panel", base), ("human", hr)):
            if did:
                x, y = REV.f(rows_fn(st, "rare")), REV.f(rows_fn(st, "nonrare"))
                dr, dn, dd = REV.drop_ci(x, B, seed), REV.drop_ci(y, B, seed), REV.did_ci(x, y, B, seed)
                out[f"{tag}_rare"] = f"{100 * x[:, 0].mean():.1f} → {100 * x[:, 1].mean():.1f}, {REV.ci_txt(dr)}"
                out[f"{tag}_nonrare"] = f"{100 * y[:, 0].mean():.1f} → {100 * y[:, 1].mean():.1f}, {REV.ci_txt(dn)}"
                out[f"{tag}_did"] = REV.ci_txt(dd)
            else:
                x = REV.f(rows_fn(st, "rare"))
                dr = REV.drop_ci(x, B, seed)
                out[f"{tag}_rare"] = f"{100 * x[:, 0].mean():.1f} → {100 * x[:, 1].mean():.1f}, {REV.ci_txt(dr)}"
        res.append(out)

    cmp("Remove decisive finding (FULL)", lambda st, n: st.rows(n, 1, "FULL"), did=True)
    cmp("Hard mode, no confirmatory finding (FULL)", lambda st, n: st.rows(n, 2, "FULL"), did=True)
    cmp("Remove decisive, no finding names the disease",
        lambda st, n: st.rows(n, 1, "FULL", keep=lambda c, st=st: not st.giveaway(c)), did=True)
    # main-arm conditions (rare): FULL vs SEL vs RAND
    for c2 in ("SEL", "RAND"):
        cmp(f"Main arm rare: FULL → {c2}",
            lambda st, n, c2=c2: [(o, p, cid) for (o, _, cid), (_, p, _) in
                                  zip(st.rows("rare", 0, "FULL"), st.rows("rare", 0, c2))] if n == "rare" else [])
    sel_gain = {}
    for tag, st in (("panel", base), ("human", hr)):
        g = st.gain_rows("rare", 0)
        ci = REV.boot_one(g.reshape(-1, 1), lambda z: z[:, 0].mean(), B, seed)
        sel_gain[tag] = REV.ci_txt(ci)

    # audit-sampling uncertainty: resample audited answers within each cell, recompute the calibrated estimates
    rng = np.random.default_rng(seed + 19)
    draws = defaultdict(list)
    for _ in range(a.draws):
        hr.calib = {k: float(np.mean(rng.choice(v, len(v)))) for k, v in cells.items()}
        x, y = REV.f(hr.rows("rare", 1, "FULL")), REV.f(hr.rows("nonrare", 1, "FULL"))
        draws["rare FULL accuracy"].append(x[:, 0].mean())
        draws["rare decisive drop"].append(REV.drop(x))
        draws["non-rare decisive drop"].append(REV.drop(y))
        draws["decisive DiD"].append(REV.drop(x) - REV.drop(y))
    hr.calib = calib
    audit_unc = {k: (float(np.quantile(v, .025)), float(np.quantile(v, .975))) for k, v in draws.items()}

    # write
    with open(OUT / "agreement.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(ag[0]))
        w.writeheader()
        w.writerows(ag)
    with open(OUT / "calibration.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["stratum", "panel", "n", "p_human_match", "n_population"])
        w.writeheader()
        for c in cal_rows:
            w.writerow({**c, "n_population": prev.get((c["stratum"], c["panel"]), 0)})
    with open(OUT / "rescored.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=sorted({k for r in res for k in r}, key=lambda k: (k != "test", k)))
        w.writeheader()
        w.writerows(res)

    def tab(sub, scale):
        return [r for r in ag if r["subset"] == sub and r["scale"] == scale]

    L = ["# Human audit of the LLM grading panel (auto-generated by scripts/19_human_audit.py)", "",
         f"50 rare main-arm first-choice answers (25 panel splits, 25 unanimous), two blinded graders. "
         f"Key/panel mismatches with current pairs.json: {len(mism)}.", "",
         "## Agreement", "", "| Subset | Comparison | 3-class agree, κ | Binary (Match vs not) agree, κ |", "|---|---|---|---|"]
    for sub in ("all", "split", "unanimous"):
        for t3, tb in zip(tab(sub, "3-class"), tab(sub, "binary")):
            L.append(f"| {sub} | {t3['comparison']} (n={t3['n']}) | {100 * t3['agree']:.0f}%, {t3['kappa']:.2f} | "
                     f"{100 * tb['agree']:.0f}%, {tb['kappa']:.2f} |")
    L += ["", f"Graders disagree on Match vs not for {disagree_bin}/50 answers. Where both graders agree on Match vs not, "
          f"they overturn the panel on {len(flips)}:", ""]
    L += [f"- {i} ({s}, {c}): {d}" for i, s, c, d in flips]
    L += ["", f"Estimated binary accuracy of the panel on all judged first-choice answers (audit cells weighted by "
          f"their share of {tot:,} answers): {100 * pop_acc:.1f}%.", "",
          "## Calibration: P(human Match | panel)", "", "| Stratum | Panel | n audited | P(human Match) | answers in study |",
          "|---|---|---|---|---|"]
    L += [f"| {c['stratum']} | {c['panel']} | {c['n']} | {c['p_human_match']:.2f} | {prev.get((c['stratum'], c['panel']), 0):,} |"
          for c in cal_rows]
    L += ["", "## Headline results: panel scoring vs human-calibrated scoring", "",
          "First-choice accuracy (%), original → perturbed, change (95% CI). Mean of three models.", "",
          "| Test | Scoring | Rare | Non-rare | DiD |", "|---|---|---|---|---|"]
    for r in res:
        for tag in ("panel", "human"):
            L.append(f"| {r['test']} | {tag} | {r[f'{tag}_rare']} | {r.get(f'{tag}_nonrare', '–')} | {r.get(f'{tag}_did', '–')} |")
    L += ["", f"Range from audit sampling alone ({a.draws} within-cell resamples of the 50 audited answers; case "
          "bootstrap not included): " + "; ".join(f"{k} {100 * lo:+.1f} to {100 * hi:+.1f}" for k, (lo, hi) in audit_unc.items()) + "."]
    L += ["", f"Selection gain (SEL − RAND, rare main arm): panel {sel_gain['panel']}, human-calibrated {sel_gain['human']}.", ""]
    (OUT / "summary.md").write_text("\n".join(L) + "\n")
    json.dump({"agreement": ag, "calibration": cal_rows, "flips": flips, "rescored": res, "selection_gain": sel_gain,
               "panel_population_accuracy": pop_acc, "audit_uncertainty": audit_unc, "key_mismatches": mism}, open(OUT / "summary.json", "w"),
              indent=1, default=float)
    print("\n".join(L))


if __name__ == "__main__":
    main()
