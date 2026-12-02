"""Statistics: bootstrap, paired contrasts, Holm, agreement, selection lift, power."""
import numpy as np
import pytest

from raredx import stats as S


def test_case_means_average_repeats_and_nan_for_missing():
    recs = [{"system": "A", "condition": "FULL", "case_id": "c1", "top1": v, "arm": "main"} for v in (1, 0, 1)]
    m = S.case_means(recs, "A", "FULL", "top1", ["c1", "c2"])
    assert m[0] == pytest.approx(2 / 3) and np.isnan(m[1])


def test_boot_ci_covers_truth_and_is_paired():
    rng = np.random.default_rng(0)
    base = rng.random(200)
    a = (base < 0.7).astype(float)
    b = a.copy()
    b[:20] = 0  # B is A with 20 extra misses -> true diff 0.1*P(a=1 in first 20)
    r = S.boot_ci(S.diff, [a, b], B=2000, seed=1)
    assert r["lo"] <= r["est"] <= r["hi"] and r["lo"] >= 0  # paired: B never better than A
    unpaired_width = 2 * 1.96 * np.sqrt(a.var() / 200 + b.var() / 200)
    assert (r["hi"] - r["lo"]) < unpaired_width  # pairing tightens the interval


def test_boot_ci_drops_incomplete_cases():
    r = S.boot_ci(S.diff, [np.array([1, 1, np.nan]), np.array([0, 0, 1])], B=200)
    assert r["n"] == 2 and r["est"] == 1.0


def test_diff_in_diff():
    assert S.diff_in_diff([1, 1], [0, 0], [1, 0], [1, 0]) == 1.0


def test_holm():
    adj = S.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj["a"] == pytest.approx(0.03) and adj["c"] == pytest.approx(0.06) and adj["b"] == pytest.approx(0.06)


def test_mcnemar_exact():
    x = np.array([1] * 10 + [0] * 2 + [1] * 30 + [0] * 58, bool)
    y = np.array([0] * 10 + [1] * 2 + [1] * 30 + [0] * 58, bool)
    r = S.mcnemar_exact(x, y)
    assert (r["b"], r["c"]) == (10, 2) and r["p"] == pytest.approx(0.0386, abs=1e-3)


def test_cohen_kappa_known_value():
    a = ["Match"] * 20 + ["Miss"] * 15 + ["Match"] * 5 + ["Miss"] * 10
    b = ["Match"] * 20 + ["Miss"] * 15 + ["Miss"] * 5 + ["Match"] * 10
    # po = 0.7; pe = 0.5*0.6 + 0.5*0.4 = 0.5 -> kappa 0.4
    assert S.cohen_kappa(a, b) == pytest.approx(0.4)


def test_fleiss_kappa_perfect_and_chance():
    assert S.fleiss_kappa(np.array([[3, 0], [0, 3], [3, 0]])) == pytest.approx(1.0)
    assert S.fleiss_kappa(np.array([[2, 1], [1, 2], [2, 1], [1, 2]])) < 0


def test_key_hit_lift(case):
    cases = {case["case_id"]: case}   # 6-item menu, key = item 5
    recs = [{"case_id": case["case_id"], "choices": [4, 5], "choices_ok": True}] * 3
    r = S.key_hit_lift(recs, cases)
    assert r["observed"] == 1.0 and r["expected_random"] == pytest.approx(1 - 10 / 15)


def test_power_increases_with_effect_and_n():
    small = S.simulate_power(30, 0.60, 0.55, sims=60, B=200, seed=3)
    big = S.simulate_power(100, 0.75, 0.55, sims=60, B=200, seed=3)
    assert big > small and big > 0.8
