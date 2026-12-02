"""OpenEvidence: manual collection sheets and ingestion into the common record schema.

OpenEvidence has no self-serve API for this use, and automating its web UI would
breach its terms, so a verified clinician/MD-student account holder pastes
prompts by hand (docs/OE_COLLECTION_SOP.md). This module (1) writes the
collection sheet with a randomised, collector-balanced order and (2) converts the
filled sheet into the same JSONL schema the API runner writes.
"""
from __future__ import annotations

import csv
import datetime as dt
import random
from pathlib import Path

from . import __version__
from .io import sha256_text
from .parse import parse_choices, parse_ranked_dx
from .prompts import LETTERS, full_prompt, rand_prompt, sel_turn1, sel_turn2
from .runner import rand_pair_for

SHEET_FIELDS = ["order", "collector", "response_id", "case_id", "condition", "repeat", "prompt_turn1",
                "choices", "prompt_turn2", "raw_response_turn1", "raw_response", "dx1", "dx2", "dx3",
                "citations", "format_retry", "collected_at", "notes"]


def make_sheet(cases: list[dict], repeat: int, conditions: list[str], collectors: list[str], seed: int,
               out_path: str | Path) -> int:
    rows = []
    for c in cases:
        for cond in conditions:
            if cond == "FULL":
                p1 = full_prompt(c)
            elif cond == "RAND":
                p1 = rand_prompt(c, rand_pair_for(c, repeat, seed))
            elif cond == "SEL":
                p1 = sel_turn1(c)
            else:
                raise ValueError(cond)
            rows.append({"response_id": f"OpenEvidence|main|{c['case_id']}|{cond}|{repeat}",
                         "case_id": c["case_id"], "condition": cond, "repeat": repeat, "prompt_turn1": p1})
    rng = random.Random(f"{seed}|oe-order|{repeat}")
    rng.shuffle(rows)  # interleave conditions so time-of-collection is not confounded with condition
    for i, r in enumerate(rows, 1):
        r["order"] = i
        r["collector"] = collectors[(i - 1) % len(collectors)] if collectors else ""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SHEET_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in SHEET_FIELDS})
    return len(rows)


def turn2_text(case: dict, letters: list[str]) -> str:
    idx = sorted(LETTERS.index(x.strip().upper()) for x in letters)
    if len(idx) != 2 or idx[0] == idx[1] or idx[-1] >= len(case["menu"]):
        raise ValueError(f"need two distinct letters within A-{LETTERS[len(case['menu']) - 1]}")
    return sel_turn2(case, idx)


def _parse_citations(cell: str) -> list[dict]:
    """Collector pastes one reference per line: 'title | url' or just a url/title."""
    out = []
    for line in (cell or "").splitlines():
        line = line.strip()
        if not line:
            continue
        if "|" in line:
            t, u = [x.strip() for x in line.rsplit("|", 1)]
        elif line.startswith("http"):
            t, u = "", line
        else:
            t, u = line, ""
        out.append({"title": t or None, "url": u or None, "kind": "cited"})
    return out


def ingest_sheet(path: str | Path, cases_by_id: dict[str, dict]) -> tuple[list[dict], list[str]]:
    """Return (records, problems). Rows without a raw_response are skipped (not yet collected)."""
    records, problems = [], []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            raw = (row.get("raw_response") or "").strip()
            if not raw:
                continue
            case = cases_by_id[row["case_id"]]
            cond = row["condition"]
            dx, ok = parse_ranked_dx(raw)
            typed = [row.get(k, "").strip() for k in ("dx1", "dx2", "dx3")]
            if all(typed):
                if ok and [d.lower() for d in dx] != [t.lower() for t in typed]:
                    problems.append(f"{row['response_id']}: typed dx differ from parsed raw_response; using typed")
                dx, ok = typed, True
            choices, cok = None, None
            if cond == "SEL":
                choices, cok = parse_choices(row.get("choices", ""), len(case["menu"]))
                if not cok:
                    problems.append(f"{row['response_id']}: invalid choices {row.get('choices')!r}")
                    ok = False
            records.append({
                "response_id": row["response_id"], "system": "OpenEvidence", "arm": "main", "search": True,
                "case_id": row["case_id"], "condition": cond, "repeat": int(row["repeat"]),
                "model_requested": "openevidence-web", "model_returned": "openevidence-web",
                "choices": choices, "choices_ok": cok, "revealed": choices if cok else None,
                "dx": dx, "parse_ok": ok, "format_retries": int(row.get("format_retry") or 0),
                "refused": False, "prompt_sha256": sha256_text(row["prompt_turn1"]),
                "citations": _parse_citations(row.get("citations", "")),
                "turns": [{"prompt": row["prompt_turn1"], "text": row.get("raw_response_turn1") or (raw if cond != "SEL" else "")},
                          *([{"prompt": row.get("prompt_turn2", ""), "text": raw}] if cond == "SEL" else [])],
                "collector": row.get("collector"), "started_at": row.get("collected_at"),
                "finished_at": row.get("collected_at"),
                "ingested_at": dt.datetime.now(dt.timezone.utc).isoformat(), "pipeline_version": __version__,
            })
    return records, problems
