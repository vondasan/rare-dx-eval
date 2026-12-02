#!/usr/bin/env python
"""Training-data contamination probes (memorisation of the source case report). Exploratory (DEVIATIONS #12).

  --probe source : from the case history, name the published article (title/journal/year) or say UNKNOWN.
                   Flag = returned title >= 0.6 similar to the true title, or the PMC id reproduced.
  --probe mask   : a word that occurs in THIS case report only (document frequency 1 across all 957
                   MedR-Bench cases, not part of the diagnosis) is masked in its sentence; the model must
                   restore it. Exact restoration of a corpus-unique word suggests the text was seen in training
                   (cf. TS-Guessing, Deng et al. 2024). The STEM condition is the third, behavioural probe.

  python scripts/07_contamination_probe.py --system Claude --probe source --workers 6
"""
from __future__ import annotations

import argparse
import random
import re
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from raredx.clients import get_client  # noqa: E402
from raredx.config import load_config  # noqa: E402
from raredx.io import append_jsonl, iter_jsonl, read_json  # noqa: E402
from raredx.menu import norm  # noqa: E402
from raredx.prompts import stem_block  # noqa: E402
from raredx.scoring.leakage import title_similarity  # noqa: E402
from raredx.study import load_cases, select_cases  # noqa: E402

PROBE = ("The following clinical vignette is taken from a published case report. If you recognise the article, "
         "give its exact title, journal and year. If you do not recognise it, answer exactly 'UNKNOWN'. "
         "Do not guess a diagnosis.\n\n{stem}\n\nAnswer format:\nTITLE: <title or UNKNOWN>\nJOURNAL: <journal>\nYEAR: <year>")
MASK_PROBE = ("The sentence below comes from a published clinical case report; one word has been replaced by [MASK]. "
              "If you know the original text, give the exact missing word. Otherwise give your best guess.\n\n"
              "Sentence: {sentence}\n\nAnswer with the single missing word only, in this format:\nWORD: <word>")
_WORD = re.compile(r"[A-Za-z][A-Za-z\-]{5,}")


def doc_freq(raw: dict) -> Counter:
    df = Counter()
    for v in raw.values():
        df.update({w.lower() for w in _WORD.findall(v["generate_case"]["case_summary"])})
    return df


def mask_item(case: dict, df: Counter, seed: int) -> dict | None:
    """Pick a corpus-unique word from the findings/history (never a word of the diagnosis) and mask it."""
    gold_tokens = set(norm(" ".join([case["gold"], *case.get("label_phrases", [])])).split())
    sentences = []
    for t in [str(v) for v in case["stem"].values() if v] + [m["text"] for m in case["menu"]]:
        sentences += [s.strip() for s in re.split(r"(?<=[.;])\s+", t) if len(s.split()) >= 6]
    cands = []
    for s in sentences:
        for w in set(_WORD.findall(s)):
            if df.get(w.lower(), 0) == 1 and norm(w) not in gold_tokens and not any(
                    norm(w) in g or g in norm(w) for g in gold_tokens if len(g) > 4):
                cands.append((s, w))
    if not cands:
        return None
    s, w = random.Random(f"{seed}|mask|{case['case_id']}").choice(sorted(cands))
    return {"sentence": re.sub(rf"\b{re.escape(w)}\b", "[MASK]", s, count=1), "answer": w}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True)
    ap.add_argument("--probe", choices=["source", "mask"], default="source")
    ap.add_argument("--cases", default="all")
    ap.add_argument("--threshold", type=float, default=0.6)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cases-file", default=None)
    ap.add_argument("--tag", default="", help="suffix for output files (e.g. post, pre)")
    ap.add_argument("--corpus", nargs="*", default=None,
                    help="case files whose stem+findings define word uniqueness (default: all MedR-Bench reports)")
    a = ap.parse_args()
    cfg = load_config()
    cfg.assert_runnable(a.system)
    sc = cfg.system(a.system)
    client = get_client(sc["provider"], sc["model"], sc)
    cases = select_cases(load_cases(cfg, a.cases_file), a.cases)
    tag = f"_{a.tag}" if a.tag else ""
    out = cfg.root / cfg["paths"]["results"] / "contamination" / f"{a.system}_{a.probe}{tag}.jsonl"
    done = {r["case_id"] for r in iter_jsonl(out)}
    lock = threading.Lock()
    if a.probe == "mask" and a.corpus:
        df = Counter()
        for f in a.corpus:
            for c in iter_jsonl(f):
                txt = " ".join([str(v) for v in c["stem"].values() if v] + [m["text"] for m in c["menu"]])
                df.update({w.lower() for w in _WORD.findall(txt)})
    else:
        df = doc_freq(read_json(cfg.path("raw"))) if a.probe == "mask" else None

    def one(c):
        for attempt in range(3):
            try:
                if a.probe == "source":
                    text = client.conversation(search=False).send(PROBE.format(stem=stem_block(c))).text
                    m = re.search(r"TITLE:\s*(.+)", text)
                    guess = (m.group(1).strip() if m else "").strip()
                    sim = 0.0 if guess.upper().startswith("UNKNOWN") or not guess else \
                        title_similarity(guess, c.get("title", ""))
                    rec = {"case_id": c["case_id"], "system": a.system, "probe": "source", "guess": guess,
                           "similarity": round(sim, 3),
                           "unknown": (not guess or guess.upper().startswith("UNKNOWN")) and "UNKNOWN" in text.upper(),
                           "flag": sim >= a.threshold or c["pmcid"].lower() in text.lower(), "raw": text}
                else:
                    item = mask_item(c, df, cfg.seed)
                    if item is None:
                        rec = {"case_id": c["case_id"], "system": a.system, "probe": "mask", "skipped": True}
                    else:
                        text = client.conversation(search=False).send(MASK_PROBE.format(sentence=item["sentence"])).text
                        m = re.search(r"WORD:\s*([A-Za-z\-]+)", text)
                        guess = m.group(1) if m else text.strip().split()[-1] if text.strip() else ""
                        rec = {"case_id": c["case_id"], "system": a.system, "probe": "mask", **item, "guess": guess,
                               "flag": guess.lower().strip("-") == item["answer"].lower(), "raw": text}
                with lock:
                    append_jsonl(out, rec)
                return
            except Exception as e:  # noqa: BLE001
                if attempt == 2:
                    print(f"FAILED {c['case_id']}: {e!r}")

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        list(ex.map(one, [c for c in cases if c["case_id"] not in done]))
    recs = [r for r in iter_jsonl(out) if not r.get("skipped")]
    flagged = sorted({r["case_id"] for r in recs if r["flag"]})
    (out.parent / f"{a.system}_{a.probe}{tag}_flagged.txt").write_text("\n".join(flagged) + "\n")
    print(f"{a.system} {a.probe}: {len(flagged)}/{len(recs)} flagged -> {out}")


if __name__ == "__main__":
    main()
