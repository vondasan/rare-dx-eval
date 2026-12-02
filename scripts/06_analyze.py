#!/usr/bin/env python
"""Produce all pre-specified tables and figures into <results>/out/.

  python scripts/06_analyze.py                       # primary analysis
  python scripts/06_analyze.py --results results/mock --allow-pending   # pipeline smoke test
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from raredx import analysis as A  # noqa: E402
from raredx import figures as F  # noqa: E402
from raredx.config import load_config  # noqa: E402
from raredx.io import read_json  # noqa: E402
from raredx.study import load_cases, load_results  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=None)
    ap.add_argument("--cases-file", default=None)
    ap.add_argument("--allow-pending", action="store_true")
    ap.add_argument("--provisional-majority", action="store_true",
                    help="INTERIM ONLY: score split-panel pairs by judge majority (before human review)")
    ap.add_argument("--exclude-cases", default=None, help="file of case ids to drop (e.g. contamination flags)")
    ap.add_argument("--bootstrap", type=int, default=None)
    a = ap.parse_args()

    cfg = load_config()
    rdir = Path(a.results) if a.results else cfg.root / cfg["paths"]["results"]
    out = rdir / "out"
    cases = load_cases(cfg, a.cases_file)
    if a.exclude_cases:
        drop = set(Path(a.exclude_cases).read_text().split())
        cases = [c for c in cases if c["case_id"] not in drop]
    by_id = {c["case_id"]: c for c in cases}
    case_ids = sorted(by_id)
    B = a.bootstrap or cfg["analysis"]["bootstrap_resamples"]
    seed = cfg.seed
    conds = cfg["study"]["conditions"]

    records = [r for r in load_results(rdir) if r["case_id"] in by_id]
    entries = read_json(rdir / "scoring" / "pairs.json")
    scored, pending = A.score_records(records, entries, cases_by_id=by_id,
                                      provisional_majority=a.provisional_majority)
    if pending and not a.allow_pending:
        sys.exit(f"{pending} diagnosis verdicts are pending (run scripts/05_score.py). Use --allow-pending to override.")

    acc = A.accuracy_table(scored, case_ids, conds, B, seed)
    A.write_csv(out / "accuracy_main.csv", acc)
    (out / "accuracy_main.md").write_text(A.accuracy_markdown(acc))
    prim = A.primary_contrasts(scored, case_ids, B, seed)
    A.write_csv(out / "contrasts_primary.csv", prim)
    A.write_csv(out / "process.csv", A.process_table(scored))
    A.write_csv(out / "selection_key_hits.csv", A.selection_table(scored, by_id))
    A.write_csv(out / "consistency.csv", A.consistency_table(scored, conds))
    F.accuracy_bars(acc, "top1", out / "fig_top1.png")
    F.accuracy_bars(acc, "top3", out / "fig_top3.png")
    F.contrast_forest(prim, out / "fig_contrasts.png", "Primary contrasts (Holm-adjusted p in CSV)")
    F.case_set_figure(cases, out / "fig_case_set.png")

    # Search-parity arm
    s_acc = A.accuracy_table(scored, case_ids, cfg["search_arm"]["conditions"], B, seed, arm="search")
    if any(r["n_cases"] for r in s_acc):
        A.write_csv(out / "accuracy_search.csv", s_acc)
        A.write_csv(out / "contrasts_search.csv", A.search_contrasts(scored, case_ids, B, seed))

    # Sensitivity analyses (ANALYSIS_PLAN section 6)
    sens = {}
    s2, _ = A.score_records(records, entries, partial_as_match=True, cases_by_id=by_id,
                            provisional_majority=a.provisional_majority)
    sens["partial_as_match"] = A.primary_contrasts(s2, case_ids, B, seed)
    s3 = [r for r in scored if not r.get("source_retrieved")]
    sens["exclude_source_retrieved"] = A.primary_contrasts(s3, case_ids, B, seed)
    s4 = [r for r in scored if r["repeat"] == 1]
    sens["repeat1_only"] = A.primary_contrasts(s4, case_ids, B, seed)
    nonpilot = [c for c in case_ids if not by_id[c].get("pilot")]
    sens["nonpilot_cases"] = A.primary_contrasts(scored, nonpilot, B, seed)
    rare_only = [c for c in case_ids if by_id[c].get("gold_is_rare")]
    if rare_only:   # principal gold entity itself is an Orphanet rare disease (curator flag)
        sens["gold_is_rare_only"] = A.primary_contrasts(scored, rare_only, B, seed)
    for name, rows in sens.items():
        A.write_csv(out / f"sensitivity_{name}.csv", rows)
    print((out / "accuracy_main.md").read_text())
    for r in prim:
        print(f"{r['id']:<14} {100*r['est']:+6.1f} pts  [{100*r['lo']:+.1f}, {100*r['hi']:+.1f}]  "
              f"p={r['p']:.3f}  p_holm={r['p_holm']:.3f}")
    print(f"tables and figures -> {out}")


if __name__ == "__main__":
    main()
