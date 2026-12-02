#!/usr/bin/env python
"""Post-cutoff control set (DEVIATIONS #13): rare-disease case reports published AFTER the models' training
cutoffs, structured with the SAME pipeline as a matched set of re-structured MedR-Bench (pre-cutoff) cases.

  python scripts/11_postcutoff.py search   --from 2026-09-01 --to 2026-11-30 --max 600
  python scripts/11_postcutoff.py fetch                         # full text from Europe PMC (open access)
  python scripts/11_postcutoff.py structure                     # gpt-oss -> MedR-Bench-style summary + labels
  python scripts/11_postcutoff.py restructure --n 100           # same pipeline on MedR-Bench raw_case text
  python scripts/11_postcutoff.py build --n 100                 # screen + sample -> data/postcutoff/cases_*.jsonl

Why a re-structured control: MedR-Bench summaries were written by GPT-4o; ours by gpt-oss-120b. Comparing
post-cutoff cases with *re-structured* pre-cutoff cases isolates publication date from the structuring pipeline.
Source: Europe PMC REST API (public, no key). Only open-access full texts are used.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import threading
import time
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from xml.etree import ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from raredx.cases import screen_record  # noqa: E402
from raredx.clients import get_client  # noqa: E402
from raredx.config import load_config  # noqa: E402
from raredx.io import append_jsonl, iter_jsonl, read_json, write_jsonl  # noqa: E402
from raredx.perturb import extract_json  # noqa: E402

EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest"
UA = {"User-Agent": "raredx-research/0.1 (academic course project)"}
SYSTEMS = ["Brain and Nerves", "Digestive System", "Bones, Joints and Muscles", "Blood, Heart and Circulation",
           "Lungs and Breathing", "Kidneys and Urinary System", "Immune System", "Endocrine System",
           "Male Reproductive System", "Female Reproductive System", "Eyes and Vision", "Skin, Hair and Nails",
           "Ear, Nose and Throat", "Mouth and Teeth", "Unclassified"]
LOCK = threading.Lock()

STRUCT_PROMPT = """You convert a published clinical case report into a structured case for a diagnosis benchmark.

Rules:
- Use ONLY information from the report. Describe the FIRST patient only; set "single_patient" false if the report
  describes several patients.
- "case_summary" must use EXACTLY this markdown layout (keep every heading; write "None reported" if absent):
- **Patient Information:** <age, sex>
- **Chief Complaint:** <...>
- **History of Present Illness:** <...>
- **Past Medical History:** <...>
- **Personal History:** <...>
- **Family History:** <...>
- **Physical Examination:**
  - <finding group>: <findings>
- **Ancillary Tests:**
  - <test name>: <result>
  (one bullet per test or test group, with the results as reported, in the order performed)
- Do NOT state the final diagnosis in the history sections.
- "diagnosis_results": the final diagnosis as a short disease name (max 12 words).
- "final_diagnosis": one sentence with the final diagnosis.
- "rare": true if the final diagnosis is a rare disease (prevalence below about 1 in 2,000; typically listed in
  Orphanet), else false. "orphanet_name": the rare-disease name as Orphanet would list it, or "".
- "body_category": the single best organ system from: {systems}

Return JSON only:
{{"single_patient": true, "case_summary": "...", "diagnosis_results": "...", "final_diagnosis": "...",
  "rare": true, "orphanet_name": "...", "body_category": "..."}}

CASE REPORT:
{text}"""


def get(url: str, timeout: float = 60) -> bytes:
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
                return r.read()
        except Exception:  # noqa: BLE001
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def xml_text(xml: bytes) -> tuple[str, str]:
    root = ET.fromstring(xml)
    title = " ".join("".join(t.itertext()) for t in root.iter("article-title"))[:300].strip()
    abstract = " ".join(" ".join(a.itertext()) for a in root.iter("abstract"))
    body = root.find(".//body")
    parts = []
    if body is not None:
        for sec in body.iter("sec"):
            st = sec.find("title")
            head = ("".join(st.itertext()).strip() if st is not None else "")
            paras = [" ".join(p.itertext()) for p in sec.findall("p")]
            if paras:
                parts.append((head + "\n" if head else "") + "\n".join(paras))
        if not parts:
            parts = [" ".join(body.itertext())]
    text = re.sub(r"[ \t]+", " ", "\n\n".join(parts))
    return title, f"{title}\n\n{abstract.strip()}\n\n{text}".strip()


def pmap(items, fn, path: Path, workers: int, key="pmcid"):
    done = {r[key]: r for r in iter_jsonl(path)}
    todo = [i for i in items if i[key] not in done]

    def one(it):
        try:
            r = fn(it)
        except Exception as e:  # noqa: BLE001
            r = {"error": repr(e)[:300]}
        r = dict(r or {}, **{key: it[key]})
        with LOCK:
            append_jsonl(path, r)
            done[it[key]] = r
    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(one, todo))
    print(f"  {path.name}: {len(done)} cached ({len(todo)} new)")
    return done


def normalize_summary(md: str) -> str:
    """Restore MedR-Bench layout: top-level '**Heading:**' lines must start with '- '."""
    out = []
    for line in (md or "").replace("\u202f", " ").splitlines():
        if line.startswith("**") and ":**" in line:
            line = "- " + line
        elif line.startswith("- ") and not line.startswith("- **"):
            line = "  " + line          # finding bullets belong under their heading
        out.append(line)
    return "\n".join(out)


def to_record(s: dict, raw: str, date: str | None) -> dict:
    cat = s.get("body_category") if s.get("body_category") in SYSTEMS else "Unclassified"
    return {"raw_case": raw, "receive_time": date, "body_category": [cat], "disorder_category": [],
            "generate_case": {"case_summary": normalize_summary(s.get("case_summary", "")), "final_diagnosis": s.get("final_diagnosis", ""),
                              "diagnosis_results": s.get("diagnosis_results", ""), "differential_diagnosis": ""},
            "checked_rare_disease": [s.get("orphanet_name") or s.get("diagnosis_results")] if s.get("rare") else []}


def structure(gen, raw: str) -> dict:
    text = gen.conversation().send(STRUCT_PROMPT.format(systems="; ".join(SYSTEMS), text=raw[:14000])).text
    js = extract_json(text)
    if not js or not js.get("case_summary"):
        return {"ok": False, "raw_reply": text[:300]}
    return {"ok": True, **js}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["search", "fetch", "structure", "restructure", "build"])
    ap.add_argument("--from", dest="date_from", default="2026-09-01")
    ap.add_argument("--to", dest="date_to", default="2026-11-30")
    ap.add_argument("--max", type=int, default=600)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    cfg = load_config()
    d = cfg.root / "data" / "postcutoff"
    d.mkdir(parents=True, exist_ok=True)

    if a.step == "search":
        q = (f'(TITLE:"case report" OR TITLE:"case presentation" OR PUB_TYPE:"Case Reports") AND ABSTRACT:"rare" '
             f'AND OPEN_ACCESS:Y AND HAS_FT:Y AND FIRST_PDATE:[{a.date_from} TO {a.date_to}]')
        cursor, hits = "*", []
        while len(hits) < a.max:
            url = (f"{EPMC}/search?query={urllib.parse.quote(q)}&format=json&pageSize=100&resultType=lite"
                   f"&cursorMark={urllib.parse.quote(cursor)}")
            js = json.loads(get(url))
            res = js.get("resultList", {}).get("result", [])
            hits += [{"pmcid": r["pmcid"], "title": r.get("title", ""), "date": r.get("firstPublicationDate")}
                     for r in res if r.get("pmcid")]
            nxt = js.get("nextCursorMark")
            if not res or not nxt or nxt == cursor:
                break
            cursor = nxt
        hits = hits[: a.max]
        write_jsonl(d / "search.jsonl", hits)
        print(f"{js.get('hitCount')} hits; kept {len(hits)} -> {d / 'search.jsonl'}")

    if a.step == "fetch":
        hits = list(iter_jsonl(d / "search.jsonl"))

        def fetch(h):
            title, text = xml_text(get(f"{EPMC}/{h['pmcid']}/fullTextXML"))
            return {"title": title, "date": h["date"], "raw": text, "chars": len(text)}
        res = pmap(hits, fetch, d / "fulltext.jsonl", a.workers)
        print(f"fetched {sum(1 for r in res.values() if r.get('raw'))}/{len(hits)}")

    sc = cfg.system("Generator")
    gen = get_client(sc["provider"], sc["model"], {**sc, "max_output_tokens": 6000})

    if a.step == "structure":
        ft = [r for r in iter_jsonl(d / "fulltext.jsonl") if r.get("raw") and r.get("chars", 0) > 1500]
        res = pmap(ft, lambda r: structure(gen, r["raw"]), d / "structured_post.jsonl", a.workers)
        print(f"structured ok: {sum(1 for r in res.values() if r.get('ok'))}/{len(ft)}")

    if a.step == "restructure":
        raw = read_json(cfg.path("raw"))
        main_cases = [json.loads(l) for l in open(cfg.path("frozen_cases"))]
        pool = sorted(c["pmcid"] for c in main_cases if c.get("role", "main") == "main")
        random.Random(f"{cfg.seed}|restructure").shuffle(pool)
        items = [{"pmcid": p} for p in pool[: a.n]]
        res = pmap(items, lambda it: structure(gen, raw[it["pmcid"]]["raw_case"]), d / "structured_pre.jsonl", a.workers)
        print(f"re-structured ok: {sum(1 for r in res.values() if r.get('ok'))}/{len(items)}")

    if a.step == "build":
        raw = read_json(cfg.path("raw"))
        scr = cfg["screen"]
        ft = {r["pmcid"]: r for r in iter_jsonl(d / "fulltext.jsonl")}
        out = {}
        for arm, path in (("post", d / "structured_post.jsonl"), ("pre", d / "structured_pre.jsonl")):
            reasons, rows = Counter(), []
            for s in iter_jsonl(path):
                if not s.get("ok"):
                    reasons["structuring failed"] += 1
                    continue
                if s.get("single_patient") is False:
                    reasons["multi-patient"] += 1
                    continue
                if arm == "post":
                    rec = to_record(s, ft[s["pmcid"]]["raw"], ft[s["pmcid"]].get("date"))
                else:
                    rec = to_record(s, raw[s["pmcid"]]["raw_case"], raw[s["pmcid"]].get("receive_time"))
                    rec["checked_rare_disease"] = raw[s["pmcid"]]["checked_rare_disease"]   # same rarity standard
                c = screen_record(s["pmcid"], rec, scr)
                if c["exclude_reasons"]:
                    reasons.update(c["exclude_reasons"])
                    continue
                rows.append(c)
            if arm == "post":   # <= max_per_disease, seeded sample
                random.Random(f"{cfg.seed}|post").shuffle(rows)
                per, keep = Counter(), []
                for c in rows:
                    if per[c["disease_key"]] < scr["max_per_disease"]:
                        keep.append(c)
                        per[c["disease_key"]] += 1
                rows = keep[: a.n]
            rows.sort(key=lambda c: c["pmcid"])
            for i, c in enumerate(rows, 1):
                c.update(case_id=f"{'PC' if arm == 'post' else 'RS'}-{i:03d}", role="main", core=False, pilot=False,
                         set=arm)
            write_jsonl(d / f"cases_{arm}.jsonl", rows)
            out[arm] = len(rows)
            print(f"{arm}: {len(rows)} eligible cases -> cases_{arm}.jsonl; excluded {dict(reasons)}")


if __name__ == "__main__":
    main()
