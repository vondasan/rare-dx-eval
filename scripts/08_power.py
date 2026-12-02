#!/usr/bin/env python
"""Monte-Carlo power for paired top-1 differences (see docs/ANALYSIS_PLAN.md section 7).

  python scripts/08_power.py --cases 30 100 --base 0.55 --deltas 0.05 0.10 0.15 0.20
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from raredx.stats import simulate_power  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, nargs="+", default=[30, 100])
    ap.add_argument("--base", type=float, default=0.55)
    ap.add_argument("--deltas", type=float, nargs="+", default=[0.05, 0.10, 0.15, 0.20])
    ap.add_argument("--rho", type=float, default=0.6)
    ap.add_argument("--case-sd", type=float, default=1.5)
    ap.add_argument("--sims", type=int, default=300)
    a = ap.parse_args()
    print(f"base accuracy {a.base:.0%}, between-system case correlation {a.rho}, case-difficulty sd {a.case_sd}")
    print("n_cases  " + "  ".join(f"+{d*100:.0f}pts" for d in a.deltas))
    for n in a.cases:
        print(f"{n:>7}  " + "  ".join(f"{simulate_power(n, a.base + d, a.base, rho=a.rho, case_sd=a.case_sd, sims=a.sims):6.2f}"
                                      for d in a.deltas))
