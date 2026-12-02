#!/usr/bin/env python
"""Connectivity check for every API system (costs a few cents at most).

  python scripts/00_check_api.py                    # ping each configured system with a 1-line prompt
  python scripts/00_check_api.py --only GPT
  python scripts/00_check_api.py --list-openai-models   # models visible on the Azure OpenAI endpoint
  python scripts/00_check_api.py --only GPT --model my-gpt55-deployment   # try a deployment name first
  python scripts/00_check_api.py --only GPT --search     # check the web_search tool (search arm)

Prints which env vars are set (never their values), the endpoint used, the model id the
API reports back, and the exact error if something fails.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from raredx.clients import get_client  # noqa: E402
from raredx.config import PLACEHOLDER, load_config  # noqa: E402

PING = "Reply with exactly: 1. OK\n2. OK\n3. OK"


def env_status(names: list[str]) -> str:
    return ", ".join(f"{n}={'set' if os.environ.get(n) else 'MISSING'}" for n in names)


def list_openai_models(cfg) -> None:
    """List deployments/models visible on the GPT endpoint (Azure v1 supports GET /models)."""
    from openai import OpenAI
    sc = cfg.system("GPT")
    base, key = os.environ.get(sc.get("base_url_env", "")), os.environ.get(sc.get("api_key_env", ""))
    if not (base and key):
        print(f"set {sc.get('api_key_env')} and {sc.get('base_url_env')} in .env first")
        return
    try:
        for m in sorted(OpenAI(api_key=key, base_url=base).models.list(), key=lambda m: m.id):
            print("   ", m.id)
        print("Note: on Azure, config `model` must be your *deployment name* (Azure AI Foundry -> Deployments),"
              " which may differ from these model ids.")
    except Exception as e:  # noqa: BLE001
        print(f"cannot list models: {type(e).__name__}: {str(e)[:200]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default=None)
    ap.add_argument("--model", default=None, help="override the model id for this check")
    ap.add_argument("--search", action="store_true")
    ap.add_argument("--list-openai-models", action="store_true")
    ap.add_argument("--quota", action="store_true", help="remaining monthly budget on the HUIT Bedrock app")
    a = ap.parse_args()
    cfg = load_config()
    if a.quota:
        from raredx.budget import huit_quota_remaining
        for label, env in (("Claude / Bedrock", "HUIT_BEDROCK_QUOTA_URL"), ("OpenAI", "HUIT_OPENAI_QUOTA_URL"),
                           ("Gemini", "HUIT_GEMINI_QUOTA_URL")):
            rem = huit_quota_remaining(env)
            print(f"{label:<17} remaining this month: " + (f"${rem:.2f}" if rem is not None else f"n/a ({env} unset/unreachable)"))
        return
    if a.list_openai_models:
        list_openai_models(cfg)
        return
    names = [a.only] if a.only else [n for n, s in cfg["systems"].items() if s["provider"] != "manual"]
    ok_all = True
    for name in names:
        sc = dict(cfg.system(name))
        envs = list(dict.fromkeys([sc.get("api_key_env", "")] + [sc[k] for k in ("base_url_env", "search_base_url_env", "region_env") if k in sc]))
        model = a.model or sc["model"]
        print(f"\n== {name} [{sc['provider']}] model={model}\n   env: {env_status([e for e in envs if e])}")
        if PLACEHOLDER in model:
            print("   SKIP: model id is REPLACE_ME (pass --model to test a candidate)")
            ok_all = False
            continue
        if a.search and name not in cfg["search_arm"].get("systems", []):
            print("   SKIP: not in search_arm.systems")
            continue
        unfilled = [e for e in envs if e and "YOUR-RESOURCE-NAME" in os.environ.get(e, "")]
        if unfilled:
            print(f"   SKIP: {unfilled} still has the YOUR-RESOURCE-NAME placeholder")
            ok_all = False
            continue
        try:
            client = get_client(sc["provider"], model, {**sc, "max_output_tokens": 2000})
            turn = client.conversation(search=a.search).send(PING)
            print(f"   OK  returned_model={turn.model_returned} stop={turn.stop_reason} "
                  f"latency={turn.latency_s}s tokens={turn.usage.get('input_tokens', turn.usage.get('prompt_token_count'))}/"
                  f"{turn.usage.get('output_tokens', turn.usage.get('candidates_token_count'))}")
            print(f"   reply: {turn.text[:80]!r}" + (f"  citations={len(turn.citations)}" if a.search else ""))
            # second turn exercises multi-turn history (needed for SEL)
            conv = client.conversation(search=False)
            conv.send("Remember the letter Q. Reply only: noted")
            t2 = conv.send("Which letter did I ask you to remember? Reply with the single letter.")
            print(f"   multi-turn: {'OK' if 'Q' in t2.text.upper() else 'FAILED'} ({t2.text[:20]!r})")
        except Exception as e:  # noqa: BLE001
            ok_all = False
            msg = str(e)
            print(f"   ERROR {type(e).__name__}: {msg[:400]}")
            if "previous_response" in msg or "store" in msg:
                print("   hint: set history_mode = \"client\" for this system in config/study.toml")
            low = msg.lower()
            if "deploymentnotfound" in low or "deployment" in low and "not" in low:
                print("   hint: Azure `model` must be the deployment name from Azure AI Foundry -> Deployments")
            if "404" in low and sc["provider"] == "openai":
                print("   hint: AZURE_OPENAI_BASE_URL must end with /openai/v1/ (and have no api-version)")
            if sc["provider"] == "anthropic_bedrock" and ("accessdenied" in low or "not authorized" in low
                                                          or "access to the model" in low or "403" in low):
                print("   hint: enable Claude Opus 5.5 model access for this AWS account/region, or check the key/role")
            if "api_key" in low and "authentication" in low:
                print("   hint: key env var empty - fill .env")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
