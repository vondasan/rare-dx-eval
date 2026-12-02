#!/usr/bin/env python
"""Publication figures for the paper (docs/figures/, PDF + 300-dpi PNG).

  python scripts/17_figures.py [--provisional-majority]

Reads results/{robustness,extensions,bias,nonrare}/summary.json plus the scored raw records (for the
precision-recall / reliability curves and per-case recomputation). Run 10, 12, 15, 16 first.

Fig 1  End-to-end study pipeline (diagram)
Fig 2  Accuracy by evidence condition, rare vs non-rare, per model
Fig 3  Contamination: post- vs pre-cutoff accuracy by condition; masked-word probe vs its control
Fig 4  Perturbation effects on rare cases (forest plot)
Fig 5  Removing the decisive finding: rare vs non-rare (per model, pooled, by test type)
Fig 6  Hard mode (all confirmatory findings removed): rare vs non-rare
Fig 7  Confidence: precision-recall curves for "is the top-1 answer correct?" + reliability diagrams
Fig 8  Between-model gaps under alternative scoring rules and prompts (sensitivity forest)
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from raredx import analysis as A  # noqa: E402
from raredx.config import load_config  # noqa: E402
from raredx.io import read_json  # noqa: E402
from raredx.study import load_results  # noqa: E402

SYSTEMS = ["Claude", "GPT", "Gemini"]
LABEL = {"Claude": "Claude Sonnet 5.5", "GPT": "GPT-5.4 mini", "Gemini": "Gemini 3.5 Flash"}
COL = {"Claude": "#D55E00", "GPT": "#0072B2", "Gemini": "#009E73"}   # Okabe-Ito, colour-blind safe
GREY, INK, MUTED = "#BBBBBB", "#222222", "#666666"
COND = {"FULL": "Full evidence", "SEL": "Model selects 2", "RAND": "Random 2", "STEM": "History only"}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300, "figure.dpi": 150, "legend.frameon": False,
})
W1, W2 = 3.5, 7.2   # single / double column width (inches)


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("wrote", out / f"{name}.pdf")


def panel(ax, letter, dx=-0.12):
    ax.text(dx, 1.06, letter, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom", ha="left")


def pct_axis(ax, lo=0, hi=1, axis="y"):
    fmt = matplotlib.ticker.PercentFormatter(1.0, decimals=0)
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)
    (ax.set_ylim if axis == "y" else ax.set_xlim)(lo, hi)


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


# ---------------------------------------------------------------------------------------------------- Fig 1
def fig_pipeline(out):
    fig, ax = plt.subplots(figsize=(W2, 4.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 66)
    ax.axis("off")

    def box(x, y, w, h, title, body="", fc="#F4F6F8", ec="#4A5560", ls="-"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=1.0", fc=fc, ec=ec, lw=0.8, ls=ls))
        ax.text(x + w / 2, y + h - 1.3, title, ha="center", va="top", fontsize=7, fontweight="bold", color=INK)
        if body:
            ax.text(x + w / 2, y + h - 4.3, body, ha="center", va="top", fontsize=6, color="#333333", linespacing=1.3)

    def arrow(x1, y1, x2, y2, style="-|>"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=8, lw=0.8,
                                     color="#4A5560", shrinkA=0, shrinkB=0))

    def band(y, h, label):
        ax.add_patch(FancyBboxPatch((0.3, y), 99.4, h, boxstyle="round,pad=0,rounding_size=1", fc="#FCFCFD",
                                    ec="#D0D6DD", lw=0.6, ls=(0, (3, 2))))
        ax.text(1.5, y + h - 0.9, label, fontsize=6.4, color=MUTED, fontweight="bold", va="top")

    # ---- 1 data
    band(46, 19.7, "1  CASES")
    box(2.5, 48, 20, 12.5, "MedR-Bench", "957 diagnosis cases from\nPMC case reports, structured\nby GPT-4o: history, test\nmenu, gold diagnosis")
    box(28, 55, 23, 6.5, "Rare: Orphanet match", "491 cases → screen → 289 (RD-)", fc="#FBEDE4", ec=COL["Claude"])
    box(28, 47.5, 23, 6.5, "Non-rare control", "466 cases → screen → 289 (NR-)", fc="#E8F1F8", ec=COL["GPT"])
    arrow(22.7, 56, 27.8, 58)
    arrow(22.7, 52, 27.8, 50.5)
    box(56.5, 48, 21, 12.5, "Post-cutoff control", "100 rare case reports\npublished Sep–Nov 2026 (PC-)\nvs 107 MedR cases re-built\nby the same pipeline (RS-)")
    box(81, 48, 17, 12.5, "Shared screen", "≥ 4 test findings\nanswer not in history\none patient, specific gold\norgan-system matched",
        fc="white", ec="#9AA4AE", ls=(0, (2, 1.5)))
    # ---- model strip
    ax.add_patch(FancyBboxPatch((2.5, 41.3), 95, 3.2, boxstyle="round,pad=0.2,rounding_size=1.0", fc="#2F3A45", ec="none"))
    ax.text(50, 42.9, "Tested: Claude Sonnet 5.5  ·  GPT-5.4 mini  ·  Gemini 3.5 Flash   |   3 ranked diagnoses per case, fresh chat",
            ha="center", va="center", fontsize=6.4, color="white", fontweight="bold")
    arrow(50, 45.9, 50, 44.8)
    # ---- 2 evaluation
    band(21.5, 18.6, "2  EVALUATION SUITE  (identical for both case sets and all models)")
    cols = [("Evidence conditions", "Full: history + all findings\nSelect: model picks 2 tests\nRandom: 2 pre-drawn tests\nHistory only: no findings"),
            ("Contamination", "source-naming probe\nmasked-word probe\npost- vs pre-cutoff accuracy\nhistory-only accuracy"),
            ("Perturbations", "reorder · paraphrase · distract\ncounterfactual (40)\nremove decisive finding\nhard mode: no confirmatory"),
            ("Behaviour", "stated confidence + abstain\nsequential test ordering\nanswer-length + prompt\nsensitivity checks")]
    for k, (t, b_) in enumerate(cols):
        box(2.5 + k * 24.5, 24, 22.5, 12.2, t, b_)
    ax.text(63.25, 22.6, "written by gpt-oss-120b, auto-checked", ha="center", va="center",
            fontsize=5.4, color=MUTED, style="italic")
    # ---- 3 scoring
    band(0.3, 19.6, "3  SCORING AND ANALYSIS")
    sc = [("Tier 1: exact match", "normalized string or\nsynonym match to gold", "-"),
          ("Tier 2: 3-judge panel", "Claude · GPT · Gemini judges\nblinded to model + condition\nmajority vote; strict rule\nas sensitivity", "-"),
          ("Tier 3: human check", "stratified 200-answer\nsample + sheets for\ngenerated items (pending)", (0, (2, 1.5))),
          ("Statistics", "case = unit of inference\npaired / unpaired bootstrap\nHolm · ECE · Brier · AUPRC", "-")]
    for k, (t, b_, ls) in enumerate(sc):
        box(2.5 + k * 24.5, 2, 22.5, 13.2, t, b_, ls=ls)
        if k:
            arrow(k * 24.5 + 0.2, 8.6, k * 24.5 + 2.3, 8.6)
    arrow(50, 21.3, 50, 15.4)
    save(fig, out, "fig1_pipeline")


# ---------------------------------------------------------------------------------------------------- Fig 2
def fig_accuracy(out, nr):
    acc = nr["accuracy"]
    fig, axes = plt.subplots(1, 4, figsize=(W2, 2.35), sharey=True)
    for ax, cond in zip(axes, ("FULL", "SEL", "RAND", "STEM")):
        x = np.arange(len(SYSTEMS))
        for j, (setn, alpha, hatch) in enumerate((("rare", 1.0, None), ("nonrare", 0.45, None))):
            vals, los, his = [], [], []
            for s in SYSTEMS:
                r = next(r for r in acc if r["system"] == s and r["condition"] == cond)
                v, n = r[setn], r[f"n_{setn}"]
                lo, hi = wilson(round(v * n), n)
                vals.append(v)
                los.append(v - lo)
                his.append(hi - v)
            ax.bar(x + (j - 0.5) * 0.38, vals, 0.36, color=[COL[s] for s in SYSTEMS], alpha=alpha,
                   edgecolor=[COL[s] for s in SYSTEMS], lw=0.7, yerr=[los, his], capsize=1.5,
                   error_kw=dict(lw=0.6, ecolor="#333333"))
        ax.set_xticks(x)
        ax.set_xticklabels([s for s in SYSTEMS])
        ax.set_title(COND[cond], fontsize=8)
        pct_axis(ax, 0, 1)
        ax.grid(axis="y", lw=0.3, color="#DDDDDD")
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Top-1 accuracy")
    from matplotlib.patches import Patch
    axes[-1].legend(handles=[Patch(fc="#777777", ec="#777777", label="Rare (n = 289)"),
                             Patch(fc="#777777", alpha=0.45, ec="#777777", label="Non-rare (n = 289)")],
                    loc="upper right", handlelength=1.2)
    save(fig, out, "fig2_accuracy_by_condition")


# ---------------------------------------------------------------------------------------------------- Fig 3
def fig_contamination(out, ext, rob):
    fig, (a, b) = plt.subplots(1, 2, figsize=(W2, 2.5), gridspec_kw=dict(width_ratios=[1.6, 1]))
    pc = ext["postcutoff"]
    conds = ["FULL", "SEL", "RAND", "STEM"]
    for i, s in enumerate(SYSTEMS):
        for k, cond in enumerate(conds):
            r = next(r for r in pc if r["system"] == s and r["condition"] == cond)
            y = k + (i - 1) * 0.22
            a.errorbar(100 * r["diff"], y, xerr=[[100 * (r["diff"] - r["lo"])], [100 * (r["hi"] - r["diff"])]],
                       fmt="o", ms=3.5, color=COL[s], lw=0.9, capsize=1.5, label=LABEL[s] if k == 0 else None)
    a.axvline(0, color=MUTED, lw=0.6, ls="--")
    a.set_yticks(range(4))
    a.set_yticklabels([COND[c] for c in conds])
    a.invert_yaxis()
    a.set_xlabel("Post-cutoff − pre-cutoff top-1 (points, 95% CI)")
    a.set_title("Newer case reports are harder only without findings")
    a.legend(loc="upper left", fontsize=6.5)
    panel(a, "A")

    probes = ext["postcutoff_probes"]
    cont = {r["system"]: r for r in rob["contamination"]}
    x = np.arange(3)
    for i, s in enumerate(SYSTEMS):
        p = next(r for r in probes if r["system"] == s)
        vals = [cont[s]["mask_hit_rate"], p["mask_pre"], p["mask_post"]]
        b.bar(x + (i - 1) * 0.26, vals, 0.24, color=COL[s], label=LABEL[s])
    b.set_xticks(x)
    b.set_xticklabels(["MedR-Bench\n(289)", "Re-structured\npre-cutoff", "Post-cutoff\n(unseen)"])
    pct_axis(b, 0, 0.6)
    b.set_ylabel("Masked word restored")
    b.set_title("Masked-word probe ≈ its control")
    b.grid(axis="y", lw=0.3, color="#DDDDDD")
    b.set_axisbelow(True)
    panel(b, "B")
    fig.tight_layout(w_pad=2.5)
    save(fig, out, "fig3_contamination")


# ---------------------------------------------------------------------------------------------------- Fig 4
def fig_perturb(out, rob):
    rows = [("Reorder findings", "p_reorder"), ("Paraphrase", "p_para"), ("Add distractors", "p_distract"),
            ("Remove decisive finding", "p_dropkey")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W2, 2.4), gridspec_kw=dict(width_ratios=[1.5, 1]))
    for i, s in enumerate(SYSTEMS):
        for k, (lab, arm) in enumerate(rows):
            r = next(r for r in rob["perturbations"] if r["system"] == s and r["arm"] == arm)
            y = k + (i - 1) * 0.22
            a.errorbar(100 * r["delta"], y, xerr=[[100 * (r["delta"] - r["lo"])], [100 * (r["hi"] - r["delta"])]],
                       fmt="o", ms=3.5, color=COL[s], lw=0.9, capsize=1.5, label=LABEL[s] if k == 0 else None)
        h = next(r for r in rob["hard_mode"] if r["system"] == s and r["condition"] == "FULL")
        y = 4 + (i - 1) * 0.22
        a.errorbar(100 * h["top1_delta"], y, xerr=[[100 * (h["top1_delta"] - h["top1_lo"])],
                                                  [100 * (h["top1_hi"] - h["top1_delta"])]],
                   fmt="s", ms=3.3, color=COL[s], lw=0.9, capsize=1.5)
    a.axvline(0, color=MUTED, lw=0.6, ls="--")
    a.axhspan(2.55, 4.45, color="#F3F3F3", zorder=-1)
    a.set_yticks(range(5))
    a.set_yticklabels([r[0] for r in rows] + ["Hard mode (all\nconfirmatory removed)"])
    a.invert_yaxis()
    a.set_xlabel("Δ top-1 vs original full case (points, 95% CI)")
    a.set_title("Surface edits barely matter; one finding does")
    a.legend(loc="lower right", fontsize=6.5)
    panel(a, "A")

    cf = {r["system"]: r for r in rob["counterfactual"]}
    left = np.zeros(3)
    for key, lab, c in (("switched_to_new", "Switched to new diagnosis", "#4D4D4D"),
                        ("stuck_on_original", "Kept original (paper's) answer", "#C44E52"),
                        ("other", "Other", GREY)):
        v = np.array([cf[s][key] / cf[s]["n"] for s in SYSTEMS])
        b.barh(range(3), v, left=left, color=c, height=0.55, label=lab)
        left += v
    b.set_yticks(range(3))
    b.set_yticklabels([LABEL[s] for s in SYSTEMS])
    for t, s in zip(b.get_yticklabels(), SYSTEMS):
        t.set_color(COL[s])
    b.invert_yaxis()
    pct_axis(b, 0, 1, axis="x")
    b.set_title(f"Counterfactual cases (n = {cf['Claude']['n']})")
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=1, fontsize=6.3)
    panel(b, "B")
    fig.tight_layout(w_pad=2)
    save(fig, out, "fig4_perturbations")


# ---------------------------------------------------------------------------------------------------- Fig 5
def fig_decisive(out, nr):
    eff = [r for r in nr["removal_effects"] if r["test"] == "Remove decisive finding" and r["scoring"] == "panel"]
    pooled = next(r for r in nr["pooled"] if r["test"] == "Remove decisive finding")
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.55), gridspec_kw=dict(width_ratios=[1.25, 0.7, 1.35]))
    a, b, c = axes
    # A: dumbbells original -> removed, per model and set
    rowsA = []
    for s in SYSTEMS:
        r = next(r for r in eff if r["system"] == s)
        rowsA += [(s, "rare", r["orig_rare"], r["pert_rare"]), (s, "nonrare", r["orig_nonrare"], r["pert_nonrare"])]
    for k, (s, setn, o, p) in enumerate(rowsA):
        y = k + (k // 2) * 0.6
        rare = setn == "rare"
        a.plot([o, p], [y, y], color=COL[s], lw=1.4, ls="-" if rare else (0, (2, 1)), alpha=1 if rare else 0.75)
        a.plot(o, y, "o", ms=4.5, mfc=COL[s], mec=COL[s])
        a.plot(p, y, "o", ms=4.5, mfc="white", mec=COL[s], mew=1.2)
        a.text(1.02, y, f"{100 * (p - o):+.0f}", va="center", fontsize=6.5, color=COL[s], transform=a.get_yaxis_transform())
    from matplotlib.lines import Line2D
    a.legend(handles=[Line2D([], [], marker="o", ls="", mfc="#555555", mec="#555555", ms=4.5, label="Full case"),
                      Line2D([], [], marker="o", ls="", mfc="white", mec="#555555", ms=4.5, label="Decisive removed")],
             loc="upper left", fontsize=6.2, handletextpad=0.2, borderaxespad=0.2)
    ys = [k + (k // 2) * 0.6 for k in range(6)]
    a.set_yticks(ys)
    a.set_yticklabels([f"{s} · {'rare' if n == 'rare' else 'non-rare'}" for s, n, _, _ in rowsA], fontsize=6.8)
    a.invert_yaxis()
    pct_axis(a, 0.0, 1.0, axis="x")
    a.set_xlabel("Top-1 accuracy")
    a.set_title("Per model")
    panel(a, "A")
    # B: pooled bars
    x = np.array([0, 1])
    o = [pooled["orig_rare"], pooled["orig_nonrare"]]
    p = [pooled["pert_rare"], pooled["pert_nonrare"]]
    b.bar(x - 0.19, o, 0.36, color="#9AA4AE", label="Full case")
    b.bar(x + 0.19, p, 0.36, color="#3B4652", label="Decisive removed")
    for xi, oi, pi in zip(x, o, p):
        b.text(xi + 0.19, pi + 0.02, f"{100 * (pi - oi):+.0f}", ha="center", fontsize=6.8, fontweight="bold")
    b.set_xticks(x)
    b.set_xticklabels(["Rare", "Non-rare"])
    pct_axis(b, 0, 1)
    b.set_ylabel("Top-1 (mean of 3 models)")
    b.set_title("Pooled")
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), fontsize=6.3)
    b.text(0.5, 0.97, f"DiD {100 * pooled['did']:+.1f}\n({100 * pooled['did_lo']:+.1f} to {100 * pooled['did_hi']:+.1f})",
           ha="center", va="top", transform=b.transAxes, fontsize=6.4, color=INK)
    panel(b, "B", dx=-0.42)
    # C: by test type
    strat = nr["by_test_type"]
    types = ["pathology/biopsy", "imaging", "genetic", "laboratory", "other"]
    for j, (setn, alpha) in enumerate((("rare", 1.0), ("nonrare", 0.5))):
        for k, t in enumerate(types):
            r = next((x for x in strat if x["set"] == setn and x["test_type"] == t), None)
            if r is None:
                continue
            y = k + (j - 0.5) * 0.34
            c.barh(y, 100 * r["drop"], 0.32, color="#3B4652", alpha=alpha)
            c.errorbar(100 * r["drop"], y, xerr=[[100 * (r["drop"] - r["lo"])], [100 * (r["hi"] - r["drop"])]],
                       fmt="none", ecolor="#222222", lw=0.6, capsize=1.2)
            c.text(1.5, y, f"n={r['n']}", va="center", fontsize=5.8, color=MUTED)
    c.set_yticks(range(len(types)))
    c.set_yticklabels(["Pathology / biopsy", "Imaging", "Genetic", "Laboratory", "Other"])
    c.invert_yaxis()
    c.axvline(0, color=MUTED, lw=0.6)
    c.set_xlim(-72, 14)
    c.set_xticks([-60, -40, -20, 0])
    c.set_xlabel("Δ top-1 when removed (points, 95% CI)")
    c.set_title("By type of decisive test")
    from matplotlib.patches import Patch
    c.legend(handles=[Patch(fc="#3B4652", label="Rare"), Patch(fc="#3B4652", alpha=0.5, label="Non-rare")],
             loc="lower left", fontsize=6.3)
    panel(c, "C")
    fig.tight_layout(w_pad=2.2)
    save(fig, out, "fig5_decisive_rare_vs_nonrare")


# ---------------------------------------------------------------------------------------------------- Fig 6
def fig_hard(out, nr):
    eff = [r for r in nr["removal_effects"] if r["scoring"] == "panel" and r["test"].startswith("Hard mode")]
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.3), sharey=True)
    for ax, cond in zip(axes, ("FULL", "SEL", "RAND")):
        x = np.arange(3)
        for j, setn in enumerate(("rare", "nonrare")):
            for i, s in enumerate(SYSTEMS):
                r = next(r for r in eff if r["system"] == s and r["test"] == f"Hard mode: {cond}")
                xo = i + (j - 0.5) * 0.36
                al = 1 if setn == "rare" else 0.45
                ax.bar(xo, r[f"orig_{setn}"], 0.33, color="none", edgecolor=COL[s], lw=0.8, alpha=al)
                ax.bar(xo, r[f"pert_{setn}"], 0.33, color=COL[s], alpha=al)
        ax.set_xticks(x)
        ax.set_xticklabels(SYSTEMS)
        ax.set_title({"FULL": "Full menu", "SEL": "Model selects 2", "RAND": "Random 2"}[cond], fontsize=8)
        pct_axis(ax, 0, 1)
        ax.grid(axis="y", lw=0.3, color="#DDDDDD")
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Top-1 accuracy")
    from matplotlib.patches import Patch
    axes[-1].legend(handles=[Patch(fc="none", ec="#555555", label="Original case"),
                             Patch(fc="#555555", label="Hard mode"),
                             Patch(fc="#555555", alpha=0.45, label="(lighter = non-rare)")],
                    loc="upper right", fontsize=6.3, handlelength=1.1)
    save(fig, out, "fig6_hard_mode")


# ---------------------------------------------------------------------------------------------------- Fig 7
def ece10(p, y, bins=10):
    """Same 10-bin ECE as scripts/12_extensions.py / 15_bias_checks.py."""
    e = 0.0
    for lo in np.linspace(0, 1, bins, endpoint=False):
        m = (p >= lo) & ((p < lo + 1 / bins) if lo < 1 - 1 / bins else (p <= 1))
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def pr_curve(p, y):
    order = np.argsort(-p, kind="mergesort")
    p, y = p[order], y[order]
    tp = np.cumsum(y)
    k = np.arange(1, len(y) + 1)
    # evaluate only at distinct thresholds
    last = np.r_[np.diff(p) != 0, True]
    prec, rec = (tp / k)[last], (tp / max(y.sum(), 1))[last]
    ap = float(np.sum(np.diff(np.r_[0, rec]) * prec))
    return np.r_[0, rec], np.r_[prec[0], prec], ap


def fig_confidence(out, scored):
    sets = [("conf", "FULLC", "Full evidence"), ("conf", "STEMC", "History only"), ("conf_hard", "FULLC", "Hard mode")]
    fig, axes = plt.subplots(2, 3, figsize=(W2, 4.5))
    for col, (arm, cond, title) in enumerate(sets):
        a, b = axes[0, col], axes[1, col]
        base = []
        for s in SYSTEMS:
            rs = [r for r in scored if r["system"] == s and r.get("arm") == arm and r["condition"] == cond and r.get("probs")]
            if not rs:
                continue
            p = np.array([r["probs"][0] for r in rs], float)
            y = np.array([r["top1"] for r in rs], float)
            rec, prec, ap = pr_curve(p, y)
            a.step(rec, prec, where="post", color=COL[s], lw=1.1, label=f"{s} (AP {ap:.2f})")
            base.append(y.mean())
            a.plot([0.88, 1.0], [y.mean()] * 2, color=COL[s], lw=1.6, solid_capstyle="butt", alpha=0.6)
            # reliability
            bins = np.linspace(0, 1, 6)
            idx = np.clip(np.digitize(p, bins) - 1, 0, 4)
            xs, ys, ns = [], [], []
            for k in range(5):
                m = idx == k
                if m.sum() >= 5:
                    xs.append(p[m].mean())
                    ys.append(y[m].mean())
                    ns.append(m.sum())
            ece = ece10(p, y)
            b.plot(xs, ys, "-o", color=COL[s], ms=3, lw=1, label=f"{s} (ECE {ece:.2f})")
        a.set_title(title)
        a.set_xlim(0, 1)
        a.set_ylim(0, 1.02)
        a.set_xlabel("Recall (share of correct answers kept)")
        a.legend(loc="lower left", fontsize=6.2)
        b.plot([0, 1], [0, 1], color=MUTED, lw=0.6, ls="--")
        b.set_xlim(0, 1)
        b.set_ylim(0, 1)
        b.set_xlabel("Stated probability of top-1")
        b.legend(loc="upper left", fontsize=6.2)
        for ax in (a, b):
            ax.grid(lw=0.3, color="#E3E3E3")
            ax.set_axisbelow(True)
    axes[0, 0].set_ylabel("Precision (accuracy above threshold)")
    axes[1, 0].set_ylabel("Observed accuracy")
    panel(axes[0, 0], "A")
    panel(axes[1, 0], "B")
    fig.tight_layout(h_pad=1.6, w_pad=1.4)
    save(fig, out, "fig7_confidence_pr_reliability")


# ---------------------------------------------------------------------------------------------------- Fig 8
def fig_model_gaps(out, bias):
    gaps = [r for r in bias["answer_length"] if "gap" in r and r["condition"] == "FULL"]
    pairs = ["Claude − GPT", "Claude − Gemini", "GPT − Gemini"]
    scorings = [("panel, original", "Judge panel (primary)"), ("strict, original", "Strict: both other judges"),
                ("panel, shortened", "Answers shortened to core dx"), ("strict, shortened", "Strict + shortened")]
    marks = ["o", "s", "^", "D"]
    fig, ax = plt.subplots(figsize=(W1 + 0.6, 2.4))
    for k, pair in enumerate(pairs):
        for j, (sc, lab) in enumerate(scorings):
            r = next(r for r in gaps if r["gap"] == pair and r["scoring"] == sc)
            y = k + (j - 1.5) * 0.17
            ax.errorbar(100 * r["est"], y, xerr=[[100 * (r["est"] - r["lo"])], [100 * (r["hi"] - r["est"])]],
                        fmt=marks[j], ms=3.3, color=["#222222", "#666666", "#8C6BB1", "#B07AA1"][j], lw=0.8,
                        capsize=1.4, label=lab if k == 0 else None, mfc="white" if j % 2 else None)
    ax.axvline(0, color=MUTED, lw=0.6, ls="--")
    ax.set_yticks(range(3))
    ax.set_yticklabels(pairs)
    ax.invert_yaxis()
    ax.set_xlabel("Between-model gap, full evidence (points, 95% CI)")
    ax.set_title("Model rankings depend on the scoring rule")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2, fontsize=6.2)
    save(fig, out, "fig8_model_gap_sensitivity")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provisional-majority", action="store_true")
    ap.add_argument("--only", default=None, help="comma list of figure numbers")
    a = ap.parse_args()
    cfg = load_config()
    root = cfg.root
    out = root / "docs" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    J = lambda p: json.loads((root / p).read_text()) if (root / p).exists() else None  # noqa: E731
    rob, ext, bias, nr = (J("results/robustness/summary.json"), J("results/extensions/summary.json"),
                          J("results/bias/summary.json"), J("results/nonrare/summary.json"))
    only = set(a.only.split(",")) if a.only else None
    want = lambda n: only is None or str(n) in only  # noqa: E731
    if want(1):
        fig_pipeline(out)
    if want(2) and nr:
        fig_accuracy(out, nr)
    if want(3):
        fig_contamination(out, ext, rob)
    if want(4):
        fig_perturb(out, rob)
    if want(5) and nr:
        fig_decisive(out, nr)
    if want(6) and nr:
        fig_hard(out, nr)
    if want(7):
        E = read_json(root / "results/scoring/pairs.json")
        scored, _ = A.score_records(load_results(root / "results"), E, provisional_majority=a.provisional_majority)
        fig_confidence(out, scored)
    if want(8):
        fig_model_gaps(out, bias)


if __name__ == "__main__":
    main()
