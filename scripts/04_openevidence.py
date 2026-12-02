#!/usr/bin/env python
"""OpenEvidence manual collection (see docs/OE_COLLECTION_SOP.md).

  python scripts/04_openevidence.py make --cases pilot --repeat 1 --collectors AB,CD,EF
  python scripts/04_openevidence.py turn2 RD-001 C F          # print the SEL second-turn prompt
  python scripts/04_openevidence.py ingest results/oe_sheets/oe_pilot_r1.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from raredx.config import load_config  # noqa: E402
from raredx.io import iter_jsonl, write_jsonl  # noqa: E402
from raredx.oe import ingest_sheet, make_sheet, turn2_text  # noqa: E402
from raredx.study import load_cases, select_cases  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--cases", default="pilot")
    m.add_argument("--repeat", type=int, default=1)
    m.add_argument("--collectors", default="")
    m.add_argument("--out", default=None)
    m.add_argument("--cases-file", default=None)
    t = sub.add_parser("turn2")
    t.add_argument("case_id")
    t.add_argument("letters", nargs=2)
    t.add_argument("--cases-file", default=None)
    b = sub.add_parser("batches", help="small prioritised batches + offline HTML worksheets (free/rate-limited account)")
    b.add_argument("--cases-per-batch", type=int, default=10, help="10 cases = 30 conversations (~40 messages)")
    b.add_argument("--repeats", default="1,2,3")
    b.add_argument("--collector", default="")
    b.add_argument("--out", default=None)
    b.add_argument("--cases-file", default=None)
    g = sub.add_parser("ingest")
    g.add_argument("sheets", nargs="+")
    g.add_argument("--cases-file", default=None)
    a = ap.parse_args()

    cfg = load_config()
    cases = load_cases(cfg, a.cases_file)
    by_id = {c["case_id"]: c for c in cases}
    if a.cmd == "make":
        sel = select_cases(cases, a.cases)
        out = Path(a.out) if a.out else cfg.root / "results/oe_sheets" / f"oe_{a.cases.replace(',', '_')}_r{a.repeat}.csv"
        n = make_sheet(sel, a.repeat, cfg["study"]["conditions"], [c for c in a.collectors.split(",") if c],
                       cfg.seed, out)
        print(f"wrote {n} rows -> {out}")
    elif a.cmd == "batches":
        from raredx.oe_batches import write_batches
        out = Path(a.out) if a.out else cfg.root / "results/oe_sheets/batches"
        man = write_batches(cases, out, [int(x) for x in a.repeats.split(",")], a.cases_per_batch,
                            cfg["study"]["conditions"], cfg.seed, a.collector)
        for m in man:
            print(f"batch {m['batch']:02d}  {m['tier']:<12} {m['n_conversations']:>3} conversations "
                  f"(>= {m['n_messages_min']} messages)  {m['worksheet']}")
        print(f"{len(man)} batches -> {out}  (work in batch order; see manifest.csv)")
    elif a.cmd == "turn2":
        print(turn2_text(by_id[a.case_id], a.letters))
    else:
        out = cfg.root / cfg["paths"]["results"] / "raw" / "OpenEvidence_main.jsonl"
        existing = {r["response_id"]: r for r in iter_jsonl(out)}
        n_new = 0
        for sheet in a.sheets:
            recs, problems = ingest_sheet(sheet, by_id)
            for p in problems:
                print("WARN", p)
            for r in recs:
                n_new += r["response_id"] not in existing
                existing[r["response_id"]] = r
        write_jsonl(out, existing.values())
        print(f"{len(existing)} OpenEvidence records ({n_new} new) -> {out}")


if __name__ == "__main__":
    main()
