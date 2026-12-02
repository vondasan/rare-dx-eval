"""Cost estimation and the HUIT API Portal quota check (API budget is limited)."""
from __future__ import annotations

import json
import os
import urllib.request

# Measured on the live Sonnet 5.5 test (2026-11-24, 15 conversations): mean tokens per *job*.
# SEL jobs have two turns. Update after the pilot with scripts/03_run_api.py output.
TOKENS_PER_JOB = {"FULL": (690, 101), "SEL": (1445, 473), "RAND": (444, 88), "KEY": (444, 88), "XSEL": (444, 88)}
# Per-system measurements (live tests 2026-11-24). GPT-5.5 output is mostly reasoning tokens.
TOKENS_PER_JOB_BY_SYSTEM = {
    "anthropic_bedrock": TOKENS_PER_JOB,
    "openai": {"FULL": (383, 929), "SEL": (599, 2325), "RAND": (255, 1269), "KEY": (255, 1269), "XSEL": (255, 1269)},  # gpt-5.4-mini pilot
    "gemini": {"FULL": (378, 1626), "SEL": (2150, 2788), "RAND": (255, 1726), "KEY": (255, 1726), "XSEL": (255, 1726)},  # gemini-3.5-flash pilot
}


def projected_cost(n_jobs: int, sysconf: dict, conditions: list[str]) -> float:
    pin, pout = sysconf.get("price_in_per_mtok", 0.0), sysconf.get("price_out_per_mtok", 0.0)
    if not conditions or n_jobs == 0:
        return 0.0
    table = TOKENS_PER_JOB_BY_SYSTEM.get(sysconf.get("provider"), TOKENS_PER_JOB)
    tin = sum(table.get(c, (1000, 250))[0] for c in conditions) / len(conditions)
    tout = sum(table.get(c, (1000, 250))[1] for c in conditions) / len(conditions)
    return n_jobs * (tin * pin + tout * pout) / 1e6


def huit_quota_remaining(quota_url_env: str = "HUIT_BEDROCK_QUOTA_URL", timeout: float = 20.0) -> float | None:
    """Remaining USD this month on one HUIT API product (each product has its own quota), or None."""
    url, key = os.environ.get(quota_url_env), os.environ.get("HUIT_API_KEY")
    if not (url and key):
        return None
    try:
        # The gateway firewall rejects Python's default User-Agent; responses may be gzip-encoded.
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}", "User-Agent": "raredx/0.1"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
        if raw[:2] == b"\x1f\x8b":
            import gzip
            raw = gzip.decompress(raw)
        return float(json.loads(raw)["remaining_limit"])
    except Exception:  # noqa: BLE001 - quota check is advisory
        return None
