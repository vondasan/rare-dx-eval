#!/usr/bin/env python
"""Collect responses from an API system. Resumable: re-run the same command to continue.

Examples
  # offline smoke test (mock client, no keys, no cost)
  python scripts/03_run_api.py --system Claude --mock --cases pilot --repeats 1

  # pilot: 30 cases x 3 conditions x 1 repeat
  python scripts/03_run_api.py --system Claude --cases pilot --repeats 1
  # full main arm (all 100 cases, 3 repeats; pilot repeat-1 records are reused automatically)
  python scripts/03_run_api.py --system Claude
  # search-parity arm (FULL + SEL, 1 repeat, web search on)
  python scripts/03_run_api.py --system GPT --arm search     # GPT + Gemini only (Claude on Bedrock: no web search)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from raredx.clients import get_client  # noqa: E402
from raredx.config import load_config  # noqa: E402
from raredx.io import iter_jsonl  # noqa: E402
from raredx.runner import build_jobs, run_all  # noqa: E402
from raredx.study import load_cases, select_cases  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", required=True, help="GPT | Gemini | Claude (as in config/study.toml)")
    ap.add_argument("--arm", default="main", choices=["main", "search", "key", "xsel", "perturb"])
    ap.add_argument("--xsel-source", help="for --arm xsel: system whose SEL choices are interpreted")
    ap.add_argument("--cases", default="all", help="all | pilot | nonpilot | comma list | file of ids")
    ap.add_argument("--cases-file", default=None, help="override frozen case file (e.g. the draft)")
    ap.add_argument("--repeats", type=int, default=None)
    ap.add_argument("--conditions", default=None, help="comma list; default from config for the arm")
    ap.add_argument("--limit", type=int, default=None, help="run at most N jobs (cost control)")
    ap.add_argument("--mock", action="store_true", help="use the offline mock client")
    ap.add_argument("--budget-usd", type=float, default=None,
                    help="stop once this run's estimated spend reaches this (default: config budget.per_run_usd)")
    ap.add_argument("--yes", action="store_true", help="skip the cost confirmation prompt")
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=1, help="parallel API calls (I/O bound)")
    ap.add_argument("--arm-name", default=None,
                    help="label for a perturbation arm (e.g. p_reorder); runs FULL x1 on --cases-file")
    a = ap.parse_args()

    cfg = load_config()
    sysconf = dict(cfg.system(a.system))
    cases = select_cases(load_cases(cfg, a.cases_file), a.cases)
    by_id = {c["case_id"]: c for c in cases}

    search = a.arm == "search"
    if a.arm == "main":
        conds, reps = cfg["study"]["conditions"], cfg["study"]["repeats"]
    elif a.arm == "search":
        allowed = cfg["search_arm"].get("systems", ["GPT", "Gemini", "Claude"])
        if a.system not in allowed:
            sys.exit(f"{a.system} is not in search_arm.systems {allowed} (e.g. Claude on Bedrock has no web search)")
        conds, reps = cfg["search_arm"]["conditions"], cfg["search_arm"]["repeats"]
        sysconf["blocked_domains"] = cfg["search_arm"]["blocked_domains"]
    elif a.arm == "perturb":
        if not (a.arm_name and a.cases_file):
            sys.exit("--arm perturb needs --arm-name and --cases-file (a perturbed case file)")
        conds, reps = ["FULL"], 1
    elif a.arm == "key":
        conds, reps = ["KEY"], cfg["study"]["repeats"]
        cases = [c for c in cases if c.get("key_pair")]
    else:
        conds, reps = ["XSEL"], cfg["study"]["repeats"]
    conds = a.conditions.split(",") if a.conditions else conds
    reps = a.repeats or reps

    xsel = None
    arm_name = a.arm_name if a.arm == "perturb" else a.arm
    if a.arm == "xsel":
        if not a.xsel_source:
            sys.exit("--arm xsel needs --xsel-source")
        src = cfg.root / cfg["paths"]["results"] / "raw" / f"{a.xsel_source}_main.jsonl"
        xsel = {(r["case_id"], r["repeat"]): r["choices"] for r in iter_jsonl(src)
                if r["condition"] == "SEL" and r.get("choices_ok")}
        cases = [c for c in cases if any((c["case_id"], r) in xsel for r in range(1, reps + 1))]
        arm_name = f"xsel:{a.xsel_source}"

    if a.mock:
        provider, model = "mock", f"mock-{a.system.lower()}"
        sysconf = {"accuracy": 0.6, "bad_format": 0.05, "gold": {c["case_id"]: c["gold"] for c in cases}}
    else:
        cfg.assert_runnable(a.system)
        provider, model = sysconf["provider"], sysconf["model"]
        if provider == "manual":
            sys.exit(f"{a.system} is collected manually: use scripts/04_openevidence.py")

    client = get_client(provider, model, sysconf)
    jobs = build_jobs(a.system, cases, conds, reps, arm=arm_name, seed=cfg.seed)
    if a.arm == "xsel":
        jobs = [j for j in jobs if (j.case_id, j.repeat) in xsel]
    suffix = arm_name if a.arm == "perturb" else (a.arm if a.arm != "xsel" else f"xsel-{a.xsel_source}")
    # Mock output goes to a separate tree so it can never be mixed into real results.
    base = cfg.root / cfg["paths"]["results"] / ("mock" if a.mock else "")
    out = Path(a.out) if a.out else base / "raw" / f"{a.system}_{suffix}.jsonl"
    print(f"{a.system} [{provider}:{model}] arm={arm_name} search={search} cases={len(cases)} "
          f"conditions={conds} repeats={reps} jobs={len(jobs)}")
    bud = cfg.raw.get("budget", {})
    price_in, price_out = sysconf.get("price_in_per_mtok", 0.0), sysconf.get("price_out_per_mtok", 0.0)
    budget = a.budget_usd if a.budget_usd is not None else (None if a.mock else bud.get("per_run_usd"))
    if not a.mock:
        from raredx.budget import huit_quota_remaining, projected_cost
        n_todo = len([j for j in jobs if j.response_id not in __import__("raredx.runner", fromlist=["done_ids"]).done_ids(out)])
        n_todo = min(n_todo, a.limit) if a.limit is not None else n_todo
        proj = projected_cost(n_todo, sysconf, conds)
        print(f"projected cost for {n_todo} jobs: ~${proj:.2f} (from measured tokens/job; prices in config)")
        if sysconf.get("quota_url_env"):
            rem = huit_quota_remaining(sysconf["quota_url_env"])
            if rem is not None:
                print(f"HUIT quota remaining this month: ${rem:.2f}")
                floor = bud.get("min_remaining_usd", 0)
                if rem - proj < floor:
                    sys.exit(f"refusing: projected ${proj:.2f} would leave < ${floor:.2f} of HUIT quota "
                             "(lower --limit, or change budget.min_remaining_usd)")
        if not a.yes and proj > bud.get("confirm_above_usd", 1.0) and sys.stdin.isatty():
            if input(f"Proceed (~${proj:.2f})? [y/N] ").strip().lower() != "y":
                sys.exit("aborted")
    stats = run_all(client, jobs, by_id, out, search=search, seed=cfg.seed, limit=a.limit, xsel_choices=xsel,
                    budget_usd=budget, price_in=price_in, price_out=price_out, workers=a.workers)
    print(stats)


if __name__ == "__main__":
    main()
