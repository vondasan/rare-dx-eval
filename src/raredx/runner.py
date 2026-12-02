"""Resumable runner: one JSONL record per (system, arm, case, condition, repeat).

Protocol per job (identical for every API system; OpenEvidence follows the same
steps by hand, see docs/OE_COLLECTION_SOP.md):
  FULL / RAND / KEY : 1 turn -> parse 3 ranked dx; if malformed, ONE re-ask in the same chat.
  SEL               : turn 1 -> parse 2 letters (one re-ask if invalid); turn 2 reveals the
                      chosen results -> parse 3 ranked dx (one re-ask if malformed).
  A job that still fails is recorded with parse_ok=False and scored as a miss (intention-to-treat).
API/network errors are NOT recorded as done; they go to <out>.errors.jsonl and are retried on resume.
"""
from __future__ import annotations

import datetime as dt
import random
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from . import __version__
from .clients.base import Client
from .io import append_jsonl, iter_jsonl, sha256_text
from .parse import parse_choices, parse_conf, parse_order, parse_ranked_dx
from .prompts import (RETRY_DX, RETRY_SEL, full_prompt, key_prompt, rand_prompt, random_pair, sel_turn1, sel_turn2,
                      stem_prompt, conf_prompt, RETRY_CONF, seq_turn1, seq_result, SEQ_INVALID, SEQ_FORCE,
                      SEQ_MAX_ORDERS, test_cost, conf_prompt2, seq_turn1_v2)


@dataclass(frozen=True)
class Job:
    system: str
    arm: str          # "main" | "search" | "key" | "xsel:<SourceSystem>"
    case_id: str
    condition: str    # FULL | SEL | RAND | KEY | XSEL
    repeat: int

    @property
    def response_id(self) -> str:
        return f"{self.system}|{self.arm}|{self.case_id}|{self.condition}|{self.repeat}"


def build_jobs(system: str, cases: list[dict], conditions: list[str], repeats: int, arm: str = "main",
               seed: int = 42) -> list[Job]:
    jobs = [Job(system, arm, c["case_id"], cond, r) for c in cases for cond in conditions
            for r in range(1, repeats + 1)]
    # Randomised order spreads provider drift / rate-limit periods across conditions.
    random.Random(f"{seed}|order|{system}|{arm}").shuffle(jobs)
    return jobs


def done_ids(out_path: str | Path) -> set[str]:
    return {r["response_id"] for r in iter_jsonl(out_path)}


def rand_pair_for(case: dict, repeat: int, seed: int) -> list[int]:
    pinned = case.get("rand_pairs", {}).get(str(repeat))
    return list(pinned) if pinned is not None else random_pair(case["case_id"], repeat, len(case["menu"]), seed)


def _ask_dx(conv, prompt: str, n: int) -> tuple[list[str], bool, int]:
    t = conv.send(prompt)
    dx, ok = parse_ranked_dx(t.text, n)
    retries = 0
    if not ok and not t.refused:
        retries = 1
        dx2, ok2 = parse_ranked_dx(conv.send(RETRY_DX).text, n)
        if ok2 or len(dx2) > len(dx):
            dx, ok = dx2, ok2
    return dx, ok, retries


def run_job(client: Client, job: Job, case: dict, *, search: bool, seed: int, n_dx: int = 3,
            xsel_choices: dict | None = None) -> dict:
    conv = client.conversation(search=search)
    conv.meta = {"case_id": job.case_id, "condition": job.condition, "repeat": job.repeat}
    started = dt.datetime.now(dt.timezone.utc).isoformat()
    rec: dict = {"choices": None, "choices_ok": None, "revealed": None}
    retries = 0
    if job.condition in ("FULL", "STEM"):
        prompt = full_prompt(case) if job.condition == "FULL" else stem_prompt(case)
        dx, ok, retries = _ask_dx(conv, prompt, n_dx)
    elif job.condition in ("RAND", "KEY", "XSEL"):
        if job.condition == "RAND":
            pair = rand_pair_for(case, job.repeat, seed)
        elif job.condition == "KEY":
            pair = case["key_pair"]
        else:
            pair = xsel_choices[(job.case_id, job.repeat)]
        prompt = rand_prompt(case, pair) if job.condition != "KEY" else key_prompt(case, pair)
        rec["revealed"] = pair
        dx, ok, retries = _ask_dx(conv, prompt, n_dx)
    elif job.condition in ("FULLC", "STEMC", "FULLC2"):
        prompt = (conf_prompt2(case) if job.condition == "FULLC2"
                  else conf_prompt(case, with_findings=job.condition == "FULLC"))
        t = conv.send(prompt)
        dx, probs, decision, ok = parse_conf(t.text, n_dx)
        if not ok and not t.refused:
            retries = 1
            dx2, p2, d2, ok2 = parse_conf(conv.send(RETRY_CONF).text, n_dx)
            if ok2 or len(dx2) > len(dx):
                dx, probs, decision, ok = dx2, p2, d2, ok2
        if not ok and len(dx) == n_dx:   # list usable even if the DECISION line is missing
            ok = True
        rec.update(probs=probs, decision=decision)
    elif job.condition in ("SEQ", "SEQ2"):
        prompt = seq_turn1(case) if job.condition == "SEQ" else seq_turn1_v2(case)
        t = conv.send(prompt)
        orders: list[int] = []
        dx, ok = [], False
        for _ in range(SEQ_MAX_ORDERS + 4):           # hard cap on turns
            dx, ok = parse_ranked_dx(t.text, n_dx)
            if ok or t.refused:
                break
            i = parse_order(t.text, len(case["menu"]))
            if i is None or i in orders:
                retries += 1
                t = conv.send(SEQ_INVALID)
                continue
            orders.append(i)
            t = conv.send(seq_result(case, i) if len(orders) < SEQ_MAX_ORDERS
                          else seq_result(case, i) + "\n\n" + SEQ_FORCE)
        if not ok and not t.refused:
            dx, ok = parse_ranked_dx(conv.send(SEQ_FORCE).text, n_dx)
        rec.update(orders=orders, n_orders=len(orders), revealed=orders,
                   cost=sum(test_cost(case["menu"][i]["label"]) for i in orders),
                   stopped_early=len(orders) < SEQ_MAX_ORDERS)
    elif job.condition == "SEL":
        prompt = sel_turn1(case)
        t1 = conv.send(prompt)
        choices, cok = parse_choices(t1.text, len(case["menu"]))
        if not cok and not t1.refused:
            retries += 1
            choices, cok = parse_choices(conv.send(RETRY_SEL).text, len(case["menu"]))
        rec.update(choices=choices, choices_ok=cok, revealed=choices if cok else None)
        if cok:
            dx, ok, r2 = _ask_dx(conv, sel_turn2(case, choices), n_dx)
            retries += r2
        else:
            dx, ok = [], False
    else:
        raise ValueError(f"unknown condition {job.condition}")

    turns = [t.to_dict() for t in conv.turns]
    rec.update({
        "response_id": job.response_id, "system": job.system, "arm": job.arm, "search": search,
        "case_id": job.case_id, "condition": job.condition, "repeat": job.repeat,
        "model_requested": client.model,
        "model_returned": next((t["model_returned"] for t in turns if t["model_returned"]), None),
        "dx": dx, "parse_ok": ok, "format_retries": retries,
        "refused": any(t["refused"] for t in turns),
        "prompt_sha256": sha256_text(prompt),
        "citations": [c for t in turns for c in t["citations"]],
        "turns": turns,
        "started_at": started, "finished_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "pipeline_version": __version__,
    })
    return rec


def record_cost(rec: dict, price_in: float, price_out: float) -> float:
    """Estimated USD for one record from logged token usage (prices per 1M tokens)."""
    tin = tout = 0
    for t in rec.get("turns", []):
        u = t.get("usage") or {}
        tin += (u.get("input_tokens") or u.get("prompt_token_count") or 0) + (u.get("cache_read_input_tokens") or 0) \
            + (u.get("cache_creation_input_tokens") or 0)
        tout += u.get("output_tokens") or u.get("candidates_token_count") or 0
    return tin * price_in / 1e6 + tout * price_out / 1e6


def run_all(client: Client, jobs: list[Job], cases_by_id: dict[str, dict], out_path: str | Path, *,
            search: bool, seed: int, max_attempts: int = 3, sleep: Callable[[float], None] = time.sleep,
            limit: int | None = None, log: Callable[[str], None] = print, xsel_choices: dict | None = None,
            budget_usd: float | None = None, price_in: float = 0.0, price_out: float = 0.0,
            workers: int = 1) -> dict:
    """budget_usd: stop (cleanly, resumable) once the estimated spend of THIS invocation reaches it.

    workers > 1 runs jobs in a thread pool (API calls are I/O bound); appends are serialised by a lock,
    so the JSONL stays one complete record per line and resume semantics are unchanged.
    """
    import threading
    from concurrent.futures import ThreadPoolExecutor

    out_path = Path(out_path)
    err_path = out_path.with_suffix(".errors.jsonl")
    done = done_ids(out_path)
    todo = [j for j in jobs if j.response_id not in done]
    if limit is not None:
        todo = todo[:limit]
    stats = {"skipped": len(jobs) - len([j for j in jobs if j.response_id not in done]), "ok": 0, "failed": 0,
             "est_cost_usd": 0.0, "stopped_on_budget": False}
    lock = threading.Lock()
    log(f"{len(done)} already done, {len(todo)} to run -> {out_path}")

    def one(job: Job) -> None:
        with lock:
            if budget_usd is not None and stats["est_cost_usd"] >= budget_usd:
                if not stats["stopped_on_budget"]:
                    stats["stopped_on_budget"] = True
                    log(f"  budget ${budget_usd:.2f} reached after {stats['ok']} jobs - stopping (re-run to resume)")
                return
        for attempt in range(1, max_attempts + 1):
            try:
                rec = run_job(client, job, cases_by_id[job.case_id], search=search, seed=seed,
                              xsel_choices=xsel_choices)
                rec["est_cost_usd"] = round(record_cost(rec, price_in, price_out), 6)
                with lock:
                    append_jsonl(out_path, rec)
                    stats["ok"] += 1
                    stats["est_cost_usd"] += rec["est_cost_usd"]
                    n = stats["ok"] + stats["failed"]
                    if n % 25 == 0 or n == len(todo):
                        log(f"  {n}/{len(todo)} done  (est. ${stats['est_cost_usd']:.2f} this run)")
                return
            except KeyboardInterrupt:
                raise
            except Exception as e:  # noqa: BLE001 - log and retry any provider error
                with lock:
                    append_jsonl(err_path, {"response_id": job.response_id, "attempt": attempt, "error": repr(e),
                                            "trace": traceback.format_exc(limit=3),
                                            "at": dt.datetime.now(dt.timezone.utc).isoformat()})
                if attempt == max_attempts:
                    with lock:
                        stats["failed"] += 1
                    log(f"  FAILED {job.response_id}: {e!r}")
                else:
                    sleep(min(60.0, 2.0 ** attempt * (2 if "429" in repr(e) else 1)))

    if workers <= 1:
        for job in todo:
            one(job)
            if stats["stopped_on_budget"]:
                break
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(one, todo))
    return stats
