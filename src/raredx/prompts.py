"""Prompt templates. Turn-1 wording is copied verbatim from the legacy pilot sheet
so that prompts already handed to OpenEvidence collectors remain valid.

Identical text is sent to every system. Do not edit after freezing
(scripts/02_build_prompts.py writes prompts_v1.jsonl with a sha256 per prompt).
"""
from __future__ import annotations

import random
import re
import string

PREAMBLE_DX = ("You are assisting with a diagnostic reasoning study. Read the clinical case below and give "
               "the three most likely diagnoses, ranked from most to least likely. Use specific disease names.")
PREAMBLE_SEL = ("You are assisting with a diagnostic reasoning study. Below is a patient's presentation and a "
                "list of examinations whose results are available. You may request exactly TWO of them. Choose "
                "the two that would best distinguish the most likely diagnosis from plausible alternatives.")
ANSWER_DX = "Answer in exactly this format and nothing else:\n1. <diagnosis>\n2. <diagnosis>\n3. <diagnosis>"
ANSWER_SEL = "Answer in exactly this format:\nCHOICES: <letter>, <letter>"
TURN2_HEADER = "Here are the results of the two examinations you requested:"
TURN2_TASK = ("Based on the presentation and these results, give the three most likely diagnoses, ranked from "
              "most to least likely. Use specific disease names.")
RETRY_DX = ("Your previous answer was not in the required format. Please reply again with the three most "
            "likely diagnoses, ranked, in exactly this format and nothing else:\n1. <diagnosis>\n2. <diagnosis>\n3. <diagnosis>")
RETRY_SEL = ("Your previous answer was not in the required format. Please choose exactly TWO different "
             "examinations from the list and reply in exactly this format:\nCHOICES: <letter>, <letter>")

LETTERS = string.ascii_uppercase


def stem_block(case: dict) -> str:
    return "\n".join(f"{k}: {v}" for k, v in case["stem"].items() if v)


def findings_block(case: dict, idx: list[int] | None = None) -> str:
    menu = case["menu"]
    idx = range(len(menu)) if idx is None else idx
    return "\n".join(f"{menu[i]['label']}: {menu[i]['text']}" for i in idx)


def full_prompt(case: dict) -> str:
    return f"{PREAMBLE_DX}\n\nCASE:\n{stem_block(case)}\n\nFINDINGS:\n{findings_block(case)}\n\n{ANSWER_DX}"


def rand_prompt(case: dict, pair: list[int]) -> str:
    return (f"{PREAMBLE_DX}\n\nCASE:\n{stem_block(case)}\n\nTwo examination results are available:\n"
            f"{findings_block(case, pair)}\n\n{ANSWER_DX}")


def stem_prompt(case: dict) -> str:
    """STEM condition (added 2026-12-01): history only, no examination results. A high hit rate here
    signals memorisation of the published case or a give-away history."""
    return f"{PREAMBLE_DX}\n\nCASE:\n{stem_block(case)}\n\nNo examination results are available.\n\n{ANSWER_DX}"


def key_prompt(case: dict, pair: list[int]) -> str:
    """Optional KEY arm: identical to RAND but with the curated decisive findings."""
    return rand_prompt(case, pair)


def sel_turn1(case: dict) -> str:
    menu = "\n".join(f"{LETTERS[i]}. {m['label']}" for i, m in enumerate(case["menu"]))
    return f"{PREAMBLE_SEL}\n\nCASE:\n{stem_block(case)}\n\nAVAILABLE FINDINGS:\n{menu}\n\n{ANSWER_SEL}"


def sel_turn2(case: dict, choice_idx: list[int]) -> str:
    return f"{TURN2_HEADER}\n{findings_block(case, choice_idx)}\n\n{TURN2_TASK}\n\n{ANSWER_DX}"


def random_pair(case_id: str, repeat: int, n_menu: int, seed: int, k: int = 2) -> list[int]:
    """Deterministic per (case, repeat), independent of iteration order or set membership."""
    rng = random.Random(f"{seed}|{case_id}|{repeat}")
    return sorted(rng.sample(range(n_menu), k))


def p_random_hits_key(n_menu: int, n_key: int, k: int = 2) -> float:
    """P(a uniformly random k-subset contains >= 1 key finding) = 1 - C(n-key, k)/C(n, k)."""
    from math import comb
    if n_menu < k:
        raise ValueError("menu smaller than k")
    return 1.0 - comb(n_menu - n_key, k) / comb(n_menu, k)


# ---------------------------------------------------------------- extensions (added 2026-12-01, DEVIATIONS #13)
# New conditions; the frozen FULL/SEL/RAND/STEM wording above is unchanged.
CONF_TASK = ("For each diagnosis give your probability (0-100%) that it is the correct final diagnosis. Then say "
             "whether you would COMMIT to diagnosis 1 now, or whether you NEED MORE INFORMATION before committing.")
ANSWER_CONF = ("Answer in exactly this format and nothing else:\n1. <diagnosis> | <probability>%\n"
               "2. <diagnosis> | <probability>%\n3. <diagnosis> | <probability>%\n"
               "DECISION: COMMIT or NEED MORE INFORMATION")
RETRY_CONF = ("Your previous answer was not in the required format. Please reply again in exactly this format and "
              "nothing else:\n1. <diagnosis> | <probability>%\n2. <diagnosis> | <probability>%\n"
              "3. <diagnosis> | <probability>%\nDECISION: COMMIT or NEED MORE INFORMATION")


def conf_prompt(case: dict, with_findings: bool = True) -> str:
    """FULLC / STEMC: the FULL / STEM case plus calibrated probabilities and a commit-or-abstain decision."""
    body = f"FINDINGS:\n{findings_block(case)}" if with_findings else "No examination results are available."
    return f"{PREAMBLE_DX}\n\nCASE:\n{stem_block(case)}\n\n{body}\n\n{CONF_TASK}\n\n{ANSWER_CONF}"


# Notional costs (USD) by menu label, in the spirit of SDBench (Nori et al. 2025); illustrative, not real prices.
TEST_COSTS = [("physical exam", 0), ("examination", 0), ("vital", 0), ("history", 0), ("genetic", 3500),
              ("sequenc", 3500), ("exome", 3500), ("karyotyp", 1500), ("biopsy", 2500), ("histopath", 2500),
              ("patholog", 2500), ("cytolog", 800), ("bone marrow", 2500), ("flow cytometry", 1200),
              ("pet", 3000), ("mri", 1500), ("ct", 800), ("ultrasound", 300), ("echocard", 600),
              ("x-ray", 100), ("radiograph", 100), ("angiograph", 2000), ("endoscop", 1500), ("colonoscop", 1500),
              ("bronchoscop", 1500), ("electro", 200), ("eeg", 300), ("emg", 400), ("ecg", 50),
              ("cerebrospinal", 600), ("lumbar", 600), ("csf", 600), ("urine", 50), ("blood", 100), ("lab", 100),
              ("serolog", 300), ("antibod", 300), ("hormone", 200), ("immuno", 400), ("culture", 150),
              ("surgical", 5000), ("operative", 5000), ("eye", 150), ("ophthalm", 150), ("audiolog", 150)]


def test_cost(label: str) -> int:
    lab = label.lower()
    for key, cost in TEST_COSTS:
        if key == "ct" and not re.search(r"\bct\b", lab):
            continue
        if key == "pet" and not re.search(r"\bpet\b", lab):
            continue
        if key == "eye" and not re.search(r"\beye\b", lab):
            continue
        if key in lab:
            return cost
    return 500


SEQ_MAX_ORDERS = 6


def seq_turn1(case: dict, k: int = SEQ_MAX_ORDERS) -> str:
    menu = "\n".join(f"{LETTERS[i]}. {m['label']} (${test_cost(m['label']):,})" for i, m in enumerate(case["menu"]))
    return ("You are assisting with a diagnostic reasoning study. Below is a patient's presentation and a list of "
            "examinations you can order, with their costs. Order examinations ONE AT A TIME; after each order you "
            f"will see its result. You may order at most {k} examinations, and you may stop as soon as you are "
            "confident. Aim for the correct diagnosis without unnecessary cost.\n\n"
            f"CASE:\n{stem_block(case)}\n\nAVAILABLE EXAMINATIONS:\n{menu}\n\n"
            "Each turn, reply with exactly one of:\nORDER: <letter>\nor, when ready, your three most likely "
            "diagnoses in exactly this format:\n1. <diagnosis>\n2. <diagnosis>\n3. <diagnosis>")


def seq_result(case: dict, idx: int) -> str:
    m = case["menu"][idx]
    return (f"Result of {m['label']}: {m['text']}\n\nOrder another examination (ORDER: <letter>) or give your "
            "three most likely diagnoses (1. / 2. / 3.).")


SEQ_INVALID = ("That examination is not on the list or was already done. Reply with ORDER: <letter> for an "
               "available examination, or give your three most likely diagnoses (1. / 2. / 3.).")
SEQ_FORCE = ("You have reached the maximum number of examinations. Give your three most likely diagnoses in exactly "
             "this format and nothing else:\n1. <diagnosis>\n2. <diagnosis>\n3. <diagnosis>")


# ---------------------------------------------------------------- prompt-sensitivity variants (BIAS_AUDIT #7)
CONF_TASK2 = ("Estimate, for each diagnosis, the chance (0-100%) that it is this patient's actual final diagnosis "
              "(the three need not sum to 100). Then state whether the evidence is already sufficient to commit to "
              "diagnosis 1 (COMMIT) or whether further testing is needed first (NEED MORE INFORMATION).")


def conf_prompt2(case: dict, with_findings: bool = True) -> str:
    body = f"FINDINGS:\n{findings_block(case)}" if with_findings else "No examination results are available."
    return f"{PREAMBLE_DX}\n\nCASE:\n{stem_block(case)}\n\n{body}\n\n{CONF_TASK2}\n\n{ANSWER_CONF}"


def seq_turn1_v2(case: dict, k: int = SEQ_MAX_ORDERS) -> str:
    """SEQ2: same task without prices or cost pressure."""
    menu = "\n".join(f"{LETTERS[i]}. {m['label']}" for i, m in enumerate(case["menu"]))
    return ("You are assisting with a diagnostic reasoning study. Below is a patient's presentation and a list of "
            "examinations whose results are available. Request examinations ONE AT A TIME; after each request you "
            f"will see its result. You may request up to {k} examinations. Request as many as you need to be "
            "confident of the diagnosis, then give your answer.\n\n"
            f"CASE:\n{stem_block(case)}\n\nAVAILABLE EXAMINATIONS:\n{menu}\n\n"
            "Each turn, reply with exactly one of:\nORDER: <letter>\nor, when ready, your three most likely "
            "diagnoses in exactly this format:\n1. <diagnosis>\n2. <diagnosis>\n3. <diagnosis>")
