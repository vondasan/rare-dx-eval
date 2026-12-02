#!/usr/bin/env python
"""Build the case set.

  python scripts/01_build_cases.py draft    # parse + screen + pin pilot + sample -> data/curation/
  # ... curators edit data/curation/menu_review.csv (docs/CASE_CURATION_SOP.md) ...
  python scripts/01_build_cases.py freeze   # apply curation -> data/frozen/cases_v1.json (+ sha256)
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from raredx.cases import assign_ids, screen_record, stratified_sample  # noqa: E402
from raredx.config import load_config  # noqa: E402
from raredx.io import iter_jsonl, read_json, sha256_file, write_json, write_jsonl  # noqa: E402
from raredx.medr import parse_case_summary  # noqa: E402
from raredx.menu import DIAGNOSTIC_STATEMENT, contains_phrase  # noqa: E402
from raredx.pilot import match_to_medr, parse_legacy_sheet  # noqa: E402

REVIEW_FIELDS = ["case_id", "pmcid", "role", "system", "gold", "synonyms", "gold_is_rare", "item", "label", "text",
                 "oracle", "diagnostic_statement", "key", "include_case", "curator", "notes"]


def draft(cfg) -> None:
    raw = read_json(cfg.path("raw"))
    scr = cfg["screen"]
    drafts = {k: screen_record(k, v, scr) for k, v in raw.items() if v.get("checked_rare_disease")}

    # --- pilot cases: recover from legacy sheet and pin verbatim
    pilot = parse_legacy_sheet(cfg.path("legacy_pilot_csv"))
    stems = {k: parse_case_summary(k, raw[k]["generate_case"]["case_summary"]).stem_text() for k in drafts}
    mapping = match_to_medr(pilot, stems)
    write_json(cfg.path("pilot_ids"), mapping)
    low = {c: m for c, m in mapping.items() if m["similarity"] < 0.9}
    if low:
        print(f"WARNING: {len(low)} pilot matches below 0.9 similarity - verify by hand: {sorted(low)}")
    pinned, pinned_ids = [], {}
    for cid, m in mapping.items():
        d = dict(drafts[m["pmcid"]])
        d["stem"] = pilot[cid]["stem"]
        phrases = d["label_phrases"]
        d["menu"] = [{"label": it["label"], "text": it["text"],
                      "oracle": bool(contains_phrase(it["text"], phrases)),
                      "diagnostic_statement": bool(DIAGNOSTIC_STATEMENT.search(it["text"])),
                      "key": bool(contains_phrase(it["text"], phrases))} for it in pilot[cid]["menu"]]
        d["rand_pairs"] = {"1": pilot[cid]["rand_pair_r1"]}
        d["pilot"] = True
        d["pinned_exclude_reasons"] = d["exclude_reasons"]   # kept for transparency, not applied
        pinned.append(d)
        pinned_ids[m["pmcid"]] = cid

    eligible = [d for d in drafts.values() if not d["exclude_reasons"] and d["pmcid"] not in pinned_ids]
    n_main, n_spare = cfg["study"]["n_cases"], cfg["study"]["n_spares"]
    chosen = stratified_sample(eligible, pinned, n_main + n_spare, scr["max_per_disease"], cfg.seed)
    main, spares = chosen[:n_main], chosen[n_main:]
    main = assign_ids(main, pinned_ids, n_main)
    for i, s in enumerate(spares, 1):
        s["case_id"] = f"SP-{i:02d}"
    for c in main:
        c["role"] = "main"
    for s in spares:
        s["role"] = "spare"

    out = cfg.path("draft_cases")
    write_jsonl(out, main + spares)
    log = cfg.root / "data/curation/screening_log.csv"
    with open(log, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pmcid", "system", "gold", "eligible", "reasons", "stem_leak_phrases", "menu_size"])
        for d in sorted(drafts.values(), key=lambda d: d["pmcid"]):
            w.writerow([d["pmcid"], d["system"], d["gold"], int(not d["exclude_reasons"]),
                        ";".join(d["exclude_reasons"]), ";".join(d["stem_leak_phrases"]), len(d["menu"])])
    write_review_sheet(cfg.path("menu_review"), main + spares)

    reasons = Counter(r for d in drafts.values() for r in d["exclude_reasons"])
    print(f"rare cases: {len(drafts)}  eligible: {len(eligible) + len(pinned)}  (incl. {len(pinned)} pinned pilot)")
    print("exclusions:", dict(reasons.most_common()))
    print("cases per system:", dict(Counter(c["system"] for c in main).most_common()))
    print(f"wrote {out}, {log}, {cfg.path('menu_review')}")


def extend(cfg, n_total: int) -> None:
    """Grow the draft set to n_total main cases (DEVIATIONS #9).

    The existing 100 main cases are kept unchanged as the *core* (ids RD-001..RD-100, incl. the 30 pilot cases);
    new cases are sampled from the remaining eligible pool with the same rules (seed, <= max_per_disease, system
    round-robin) and get ids RD-101.. in (system, pmcid) order. Whatever is left becomes spares (SP-..).
    """
    raw = read_json(cfg.path("raw"))
    scr = cfg["screen"]
    drafts = {k: screen_record(k, v, scr) for k, v in raw.items() if v.get("checked_rare_disease")}
    old = list(iter_jsonl(cfg.path("draft_cases")))
    core = [c for c in old if c["role"] == "main"]
    for c in core:
        c["core"] = True
    taken = {c["pmcid"] for c in core}
    eligible = [d for d in drafts.values() if not d["exclude_reasons"] and d["pmcid"] not in taken]
    chosen = stratified_sample(eligible, core, len(eligible) + len(core), scr["max_per_disease"], cfg.seed)
    new = [c for c in chosen if c["pmcid"] not in taken]
    add, spares = new[: n_total - len(core)], new[n_total - len(core):]
    add.sort(key=lambda c: (c["system"], c["pmcid"]))
    for i, c in enumerate(add, start=len(core) + 1):
        c.update(case_id=f"RD-{i:03d}", role="main", core=False, pilot=False)
    for i, c in enumerate(spares, 1):
        c.update(case_id=f"SP-{i:02d}", role="spare", core=False, pilot=False)
    out = cfg.root / "data/curation/cases_300.jsonl"
    write_jsonl(out, core + add + spares)
    main = core + add
    print(f"core {len(core)} + new {len(add)} = {len(main)} main cases; {len(spares)} spares -> {out}")
    print("cases per system:", dict(Counter(c["system"] for c in main).most_common()))


def nonrare(cfg, n_total: int) -> None:
    """Non-rare control set (DEVIATIONS #14): MedR-Bench diagnosis cases WITHOUT an Orphanet match, screened with the
    same rules as the rare set (minus `not_rare`), sampled to match the organ-system mix of the 289 frozen rare cases
    (<= max_per_disease, seeded). Shortfalls in a system are filled round-robin from the leftover pool.
    -> data/nonrare/cases_nr.jsonl (ids NR-001..; menus uncurated, like the rare extension RD-101..)
    """
    import random
    raw = read_json(cfg.path("raw"))
    scr = cfg["screen"]
    pool = []
    for k, v in raw.items():
        if v.get("checked_rare_disease"):
            continue
        d = screen_record(k, v, scr)
        d["exclude_reasons"] = [r for r in d["exclude_reasons"] if r != "not_rare"]
        if not d["exclude_reasons"]:
            pool.append(d)
    rare = list(iter_jsonl(cfg.path("frozen_cases")))
    target = Counter(c["system"] for c in rare)
    rng = random.Random(f"{cfg.seed}|nonrare")
    pool.sort(key=lambda c: c["pmcid"])
    rng.shuffle(pool)
    by_sys: dict[str, list[dict]] = {}
    for c in pool:
        by_sys.setdefault(c["system"], []).append(c)
    chosen, per_dis = [], Counter()

    def take(s):
        while by_sys.get(s):
            c = by_sys[s].pop()
            if per_dis[c["disease_key"]] < scr["max_per_disease"]:
                chosen.append(c)
                per_dis[c["disease_key"]] += 1
                return True
        return False
    short = 0
    for s, n in sorted(target.items()):
        for _ in range(n):
            short += not take(s)
    systems = sorted(by_sys)
    i = 0
    while short and any(by_sys.values()):
        if take(systems[i % len(systems)]):
            short -= 1
        i += 1
    chosen = chosen[:n_total]
    chosen.sort(key=lambda c: (c["system"], c["pmcid"]))
    for i, c in enumerate(chosen, 1):
        c.update(case_id=f"NR-{i:03d}", role="main", core=False, pilot=False, gold_is_rare=False)
    out = cfg.root / "data/nonrare/cases_nr.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(out, chosen)
    (out.parent / (out.name + ".sha256")).write_text(sha256_file(out) + "\n")
    got = Counter(c["system"] for c in chosen)
    print(f"non-rare eligible pool {len(pool)}; chose {len(chosen)} -> {out}")
    print("system  rare -> non-rare:", {s: (target[s], got[s]) for s in sorted(set(target) | set(got))})


def write_review_sheet(path: Path, cases: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=REVIEW_FIELDS)
        w.writeheader()
        for c in cases:
            for i, it in enumerate(c["menu"]):
                w.writerow({"case_id": c["case_id"], "pmcid": c["pmcid"], "role": c["role"], "system": c["system"],
                            "gold": c["gold"], "synonyms": "; ".join(c.get("synonyms", [])) if i == 0 else "",
                            "gold_is_rare": "" if i == 0 else "-",
                            "item": i, "label": it["label"], "text": it["text"], "oracle": int(it["oracle"]),
                            "diagnostic_statement": int(it["diagnostic_statement"]), "key": int(it["key"]),
                            "include_case": 1, "curator": "", "notes": ""})


def freeze(cfg, allow_uncurated: bool) -> None:
    cases = {c["case_id"]: c for c in iter_jsonl(cfg.path("draft_cases"))}
    rows = list(csv.DictReader(open(cfg.path("menu_review"), encoding="utf-8")))
    if not allow_uncurated and not any(r["curator"].strip() for r in rows):
        sys.exit("menu_review.csv has no curator initials - curate first (or pass --allow-uncurated for a dry run).")
    by_case: dict[str, list[dict]] = {}
    for r in rows:
        by_case.setdefault(r["case_id"], []).append(r)
    dropped = []
    for cid, items in by_case.items():
        c = cases[cid]
        if any(r["include_case"].strip() == "0" for r in items):
            dropped.append(cid)
            continue
        syn = next((r["synonyms"] for r in items if r["synonyms"].strip()), "")
        c["synonyms"] = [s.strip() for s in syn.split(";") if s.strip()]
        rare_flag = next((r["gold_is_rare"].strip() for r in items if r["gold_is_rare"].strip() in ("0", "1")), "")
        c["gold_is_rare"] = {"1": True, "0": False}.get(rare_flag)  # None = not curated
        new_menu = []
        for r in sorted(items, key=lambda r: int(r["item"])):
            if r["label"].strip().upper() == "DROP":
                continue
            it = dict(c["menu"][int(r["item"])])
            it["label"], it["key"] = r["label"].strip(), r["key"].strip() == "1"
            new_menu.append(it)
        if new_menu != c["menu"] and c.get("pilot"):
            print(f"NOTE: pilot case {cid} menu edited - its legacy prompts are now stale (log in DEVIATIONS.md)")
        c["menu"] = new_menu
        c["curator"] = ",".join(sorted({r["curator"].strip() for r in items if r["curator"].strip()}))
    main = [c for c in cases.values() if c["role"] == "main" and c["case_id"] not in dropped]
    spares = [c for c in cases.values() if c["role"] == "spare" and c["case_id"] not in dropped]
    while len(main) < cfg["study"]["n_cases"] and spares:
        sp = spares.pop(0)
        sp["replaces"] = dropped[len(main) - cfg["study"]["n_cases"]] if dropped else None
        main.append(sp)
    for c in main:
        n = len(c["menu"])
        if not (cfg["screen"]["min_findings"] <= n <= cfg["screen"]["max_findings"]) and not c.get("pilot"):
            print(f"WARNING {c['case_id']}: menu size {n} outside [{cfg['screen']['min_findings']}, {cfg['screen']['max_findings']}]")
        if not any(m["key"] for m in c["menu"]):
            print(f"WARNING {c['case_id']}: no key finding flagged")
    main.sort(key=lambda c: c["case_id"])
    out = cfg.path("frozen_cases")
    write_json(out, {"version": "v1", "seed": cfg.seed, "n": len(main), "cases": main})
    sha = sha256_file(out)
    (out.parent / (out.name + ".sha256")).write_text(sha + "\n")
    print(f"froze {len(main)} cases -> {out}  sha256={sha[:16]}...  dropped={dropped}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["draft", "freeze", "extend", "nonrare"])
    ap.add_argument("--allow-uncurated", action="store_true")
    ap.add_argument("--n-total", type=int, default=300)
    a = ap.parse_args()
    cfg = load_config()
    if a.step == "extend":
        extend(cfg, a.n_total)
    elif a.step == "nonrare":
        nonrare(cfg, a.n_total)
    else:
        draft(cfg) if a.step == "draft" else freeze(cfg, a.allow_uncurated)
