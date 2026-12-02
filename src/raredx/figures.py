"""Figures (matplotlib, imported lazily). Colour-blind-safe palette, one colour per condition."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

COND_COLORS = {"FULL": "#3B6FB6", "SEL": "#D9822B", "RAND": "#8C8C8C", "KEY": "#2E9E6B"}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def accuracy_bars(rows: list[dict], metric: str, out: Path) -> None:
    plt = _plt()
    systems = list(dict.fromkeys(r["system"] for r in rows))
    conds = list(dict.fromkeys(r["condition"] for r in rows))
    w = 0.8 / len(conds)
    fig, ax = plt.subplots(figsize=(1.8 + 1.5 * len(systems), 3.6))
    for j, c in enumerate(conds):
        xs, ys, lo, hi = [], [], [], []
        for i, s in enumerate(systems):
            r = next((r for r in rows if r["system"] == s and r["condition"] == c), None)
            if r is None or np.isnan(r[metric]):
                continue
            xs.append(i + (j - (len(conds) - 1) / 2) * w)
            ys.append(100 * r[metric])
            lo.append(100 * (r[metric] - r[f"{metric}_lo"]))
            hi.append(100 * (r[f"{metric}_hi"] - r[metric]))
        ax.bar(xs, ys, width=w * 0.92, color=COND_COLORS.get(c, "#555"), label=c)
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor="#222", elinewidth=1, capsize=2)
    ax.set_xticks(range(len(systems)), systems)
    ax.set_ylabel(f"{'Top-1' if metric == 'top1' else 'Top-3'} accuracy (%)")
    ax.set_ylim(0, 100)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=len(conds), loc="upper center", bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def contrast_forest(rows: list[dict], out: Path, title: str) -> None:
    plt = _plt()
    rows = [r for r in rows if not np.isnan(r.get("est", np.nan))]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(6.5, 0.45 * len(rows) + 1))
    for i, r in enumerate(rows[::-1]):
        ax.plot([100 * r["lo"], 100 * r["hi"]], [i, i], color="#333", lw=1.4)
        ax.plot(100 * r["est"], i, "o", color="#3B6FB6")
    ax.axvline(0, color="#999", lw=0.8, ls="--")
    ax.set_yticks(range(len(rows)), [r["contrast"] for r in rows[::-1]], fontsize=8)
    ax.set_xlabel("Difference in top-1 accuracy (percentage points, 95% bootstrap CI)")
    ax.set_title(title, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def case_set_figure(cases: list[dict], out: Path) -> None:
    plt = _plt()
    by_sys = Counter(c["system"] for c in cases)
    sizes = Counter(len(c["menu"]) for c in cases)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [2, 1]})
    names = sorted(by_sys, key=by_sys.get)
    a.barh(names, [by_sys[n] for n in names], color="#3B6FB6")
    a.set_xlabel("Cases")
    a.spines[["top", "right"]].set_visible(False)
    ks = sorted(sizes)
    b.bar(ks, [sizes[k] for k in ks], color="#D9822B")
    b.set_xlabel("Evidence-menu size")
    b.set_ylabel("Cases")
    b.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)
