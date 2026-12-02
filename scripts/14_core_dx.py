#!/usr/bin/env python
"""Answer-length bias check (docs/BIAS_AUDIT.md #2): reduce every repeat-1 top-1 answer of the main arm to its core
diagnosis with fixed, model-free text rules, then re-judge with the same panel (05_score.py collect/judge).

Rules: delete parenthetical/bracketed text, then cut at the first connector (with/without, secondary to, due to,
caused by, associated with, induced by, related to, presenting, complicated by, in the setting of, in a/an, vs,
versus, or, comma, semicolon, colon, spaced dash). Writes results/raw/<System>_coredx.jsonl (arm "coredx").
Deliberately harsh: it can also remove defining qualifiers ("pulmonary atresia WITH VSD"); applied equally to all.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from raredx.config import load_config  # noqa: E402
from raredx.io import write_jsonl  # noqa: E402
from raredx.study import load_results  # noqa: E402

PAREN = re.compile(r"\s*[\(\[][^\)\]]*[\)\]]")
CUT = re.compile(r"\s*(,|;|:|\s[–—-]\s|\bwith(?:out)?\b|\bsecondary to\b|\bdue to\b|\bcaused by\b|\bassociated with\b|"
                 r"\binduced by\b|\brelated to\b|\bpresenting\b|\bcomplicated by\b|\bin the setting of\b|\bin an?\b|"
                 r"\bvs\.?\b|\bversus\b|\bor\b)", re.I)


def core(s: str) -> str:
    t = PAREN.sub("", s).strip()
    c = CUT.split(t, maxsplit=1)[0].strip(" .")
    return c if len(c) >= 3 else s


def main() -> None:
    cfg = load_config()
    recs = [r for r in load_results(cfg.root / "results") if r.get("arm") == "main" and r["repeat"] == 1]
    for s in ("Claude", "GPT", "Gemini"):
        out = []
        for r in recs:
            if r["system"] != s:
                continue
            n = {k: r[k] for k in ("system", "case_id", "condition", "repeat", "parse_ok", "model_returned")}
            dx = list(r.get("dx") or [])
            if dx:
                dx[0] = core(dx[0])
            n.update(arm="coredx", dx=dx, response_id=r["response_id"].replace("|main|", "|coredx|"),
                     orig_top1=(r.get("dx") or [None])[0], turns=[], citations=[])
            out.append(n)
        write_jsonl(cfg.root / "results" / "raw" / f"{s}_coredx.jsonl", out)
        print(s, len(out), "records;", sum(1 for x in out if x["dx"] and x["dx"][0] != x["orig_top1"]), "shortened")


if __name__ == "__main__":
    main()
