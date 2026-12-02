"""Shared helpers for the CLI scripts: loading cases, selecting subsets, loading results."""
from __future__ import annotations

from pathlib import Path

from .config import Config
from .io import iter_jsonl, read_json


def load_cases(cfg: Config, path: str | Path | None = None, include_spares: bool = False) -> list[dict]:
    path = Path(path) if path else cfg.path("frozen_cases")
    if not path.exists():
        raise SystemExit(f"{path} not found. Run scripts/01_build_cases.py draft (and freeze) first.")
    if path.suffix == ".jsonl":
        cases = list(iter_jsonl(path))
        return cases if include_spares else [c for c in cases if c.get("role", "main") == "main"]
    return read_json(path)["cases"]


def select_cases(cases: list[dict], which: str) -> list[dict]:
    if which == "all":
        return cases
    if which == "core":
        return [c for c in cases if c.get("core", c.get("pilot"))]
    if which == "pilot":
        return [c for c in cases if c.get("pilot")]
    if which == "nonpilot":
        return [c for c in cases if not c.get("pilot")]
    ids = set(Path(which).read_text().split()) if Path(which).exists() else set(which.split(","))
    return [c for c in cases if c["case_id"] in ids]


def load_results(results_dir: Path) -> list[dict]:
    recs = []
    for p in sorted((results_dir / "raw").glob("*.jsonl")):
        if p.name.endswith(".errors.jsonl"):
            continue
        recs.extend(iter_jsonl(p))
    seen, out = set(), []
    for r in recs:  # last write wins if a record was re-run
        if r["response_id"] in seen:
            out = [x for x in out if x["response_id"] != r["response_id"]]
        seen.add(r["response_id"])
        out.append(r)
    return out
