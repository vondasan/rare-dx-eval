"""Statistics (numpy only).

Unit of inference = case. Repeats are averaged within case (they are not
independent observations). All systems/conditions are resampled with the SAME
case indices, so differences are paired.

Primary family (Holm-adjusted, see docs/ANALYSIS_PLAN.md):
  H1  top-1 FULL: OpenEvidence - each general model
  H2  selection gain (SEL - RAND) per system
  H3  difference in selection gain: OpenEvidence - each general model (interaction)
"""
from __future__ import annotations

from math import comb

import numpy as np


# ---------------------------------------------------------------- data shaping
def case_means(records: list[dict], system: str, condition: str, metric: str, case_ids: list[str],
               arm: str = "main") -> np.ndarray:
    """Per-case mean of a 0/1 metric over repeats; NaN where a case has no data."""
    acc: dict[str, list[float]] = {c: [] for c in case_ids}
    for r in records:
        if r["system"] == system and r["condition"] == condition and r.get("arm", "main") == arm and r["case_id"] in acc:
            acc[r["case_id"]].append(float(r[metric]))
    return np.array([np.mean(v) if v else np.nan for v in acc.values()])


# ---------------------------------------------------------------- bootstrap
def bootstrap_indices(n: int, B: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(B, n))


def boot_ci(stat_fn, arrays: list[np.ndarray], B: int = 10000, seed: int = 42, alpha: float = 0.05) -> dict:
    """Percentile CI for stat_fn(*arrays) with paired case resampling.

    Cases with NaN in ANY array are dropped first (complete-case, paired).
    """
    arrays = [np.asarray(a, float) for a in arrays]
    keep = np.all([~np.isnan(a) for a in arrays], axis=0)
    arrays = [a[keep] for a in arrays]
    n = int(keep.sum())
    if n == 0:
        return {"est": np.nan, "lo": np.nan, "hi": np.nan, "n": 0, "p": np.nan}
    est = float(stat_fn(*arrays))
    idx = bootstrap_indices(n, B, seed)
    boots = np.array([stat_fn(*[a[i] for a in arrays]) for i in idx])
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    # two-sided bootstrap p-value for H0: stat = 0 (proportion of resamples on the other side of 0)
    p = float(min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean())))
    return {"est": est, "lo": float(lo), "hi": float(hi), "n": n, "p": p}


def mean(a):
    return float(np.mean(a))


def diff(a, b):
    return float(np.mean(a) - np.mean(b))


def diff_in_diff(a1, a2, b1, b2):
    """(mean a1 - mean a2) - (mean b1 - mean b2), e.g. selection gain OE minus selection gain GPT."""
    return float((np.mean(a1) - np.mean(a2)) - (np.mean(b1) - np.mean(b2)))


# ---------------------------------------------------------------- tests
def mcnemar_exact(x: np.ndarray, y: np.ndarray) -> dict:
    """Exact McNemar on paired binary outcomes (sensitivity analysis, repeat-1 or majority-vote)."""
    x, y = np.asarray(x, bool), np.asarray(y, bool)
    b, c = int((x & ~y).sum()), int((~x & y).sum())
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "p": 1.0}
    k = min(b, c)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"b": b, "c": c, "p": p}


def holm(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


# ---------------------------------------------------------------- agreement
def cohen_kappa(a: list, b: list) -> float:
    a, b = list(a), list(b)
    if len(a) != len(b) or not a:
        raise ValueError("need two equal-length, non-empty rating lists")
    cats = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def fleiss_kappa(table: np.ndarray) -> float:
    """table[i, j] = number of raters (repeats) assigning subject i to category j; equal raters per row."""
    table = np.asarray(table, float)
    n_raters = table.sum(axis=1)
    if not np.allclose(n_raters, n_raters[0]):
        raise ValueError("Fleiss kappa needs the same number of ratings per subject")
    r = n_raters[0]
    p_j = table.sum(axis=0) / table.sum()
    P_i = (np.sum(table ** 2, axis=1) - r) / (r * (r - 1))
    Pbar, Pe = P_i.mean(), np.sum(p_j ** 2)
    return float(1.0 if Pe == 1 else (Pbar - Pe) / (1 - Pe))


def repeat_consistency(records: list[dict], system: str, condition: str, arm: str = "main") -> dict:
    """Share of cases whose normalized top-1 dx string is identical across all repeats,
    and Fleiss kappa of top-1 correctness across repeats."""
    from .scoring.match import norm_dx
    by_case: dict[str, list[dict]] = {}
    for r in records:
        if r["system"] == system and r["condition"] == condition and r.get("arm", "main") == arm:
            by_case.setdefault(r["case_id"], []).append(r)
    full = [v for v in by_case.values() if len(v) >= 2]
    if not full:
        return {"identical_top1": np.nan, "fleiss_kappa_correct": np.nan, "n_cases": 0}
    k = min(len(v) for v in full)
    same = np.mean([len({norm_dx((r["dx"] or [""])[0]) for r in v[:k]}) == 1 for v in full])
    table = np.array([[sum(r["top1"] for r in v[:k]), k - sum(r["top1"] for r in v[:k])] for v in full])
    try:
        fk = fleiss_kappa(table)
    except ZeroDivisionError:
        fk = np.nan
    return {"identical_top1": float(same), "fleiss_kappa_correct": fk, "n_cases": len(full)}


# ---------------------------------------------------------------- selection quality
def key_hit_lift(sel_records: list[dict], cases_by_id: dict[str, dict]) -> dict:
    """Observed P(selected pair contains >=1 key finding) vs the expectation under random choice.

    Interpretation-free measure of selection skill (Nori et al. 2025 / Qiu et al. 2025 motivate
    scoring information gathering separately from the final diagnosis).
    """
    from .prompts import p_random_hits_key
    obs, exp = [], []
    for r in sel_records:
        case = cases_by_id[r["case_id"]]
        keys = {i for i, m in enumerate(case["menu"]) if m.get("key")}
        if not keys or not r.get("choices_ok"):
            continue
        obs.append(float(bool(keys & set(r["choices"]))))
        exp.append(p_random_hits_key(len(case["menu"]), len(keys)))
    if not obs:
        return {"observed": np.nan, "expected_random": np.nan, "lift": np.nan, "n": 0}
    return {"observed": float(np.mean(obs)), "expected_random": float(np.mean(exp)),
            "lift": float(np.mean(obs) - np.mean(exp)), "n": len(obs)}


# ---------------------------------------------------------------- power
def simulate_power(n_cases: int, p_a: float, p_b: float, rho: float = 0.6, case_sd: float = 1.5,
                   repeats: int = 3, B: int = 400, sims: int = 300, seed: int = 0, alpha: float = 0.05) -> float:
    """Monte-Carlo power for a paired difference in case-level accuracy.

    Probit model: case i has latent difficulty u_i (sd=case_sd) shared between the two
    systems with correlation rho; P(correct) = Phi(z + u_i), with z chosen so the
    marginal accuracy equals p_a / p_b. Each repeat is a Bernoulli draw. Returns the
    share of simulated studies whose paired bootstrap CI for (A - B) excludes 0.
    """
    from statistics import NormalDist
    nd = NormalDist()
    rng = np.random.default_rng(seed)
    scale = np.sqrt(1 + case_sd ** 2)
    za, zb = nd.inv_cdf(p_a) * scale, nd.inv_cdf(p_b) * scale
    phi = np.vectorize(nd.cdf)
    hits = 0
    for _ in range(sims):
        shared = rng.standard_normal(n_cases)
        ua = case_sd * (np.sqrt(rho) * shared + np.sqrt(1 - rho) * rng.standard_normal(n_cases))
        ub = case_sd * (np.sqrt(rho) * shared + np.sqrt(1 - rho) * rng.standard_normal(n_cases))
        a = (rng.random((n_cases, repeats)) < phi(za + ua)[:, None]).mean(axis=1)
        b = (rng.random((n_cases, repeats)) < phi(zb + ub)[:, None]).mean(axis=1)
        d = a - b
        boots = d[rng.integers(0, n_cases, size=(B, n_cases))].mean(axis=1)
        lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
        hits += bool(lo > 0 or hi < 0)
    return hits / sims
