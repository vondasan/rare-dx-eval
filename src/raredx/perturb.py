"""Synthetic perturbations of frozen cases (robustness and contamination arms, DEVIATIONS #12).

Every perturbed case keeps the original ``case_id`` and gold label (so judge verdicts are shared and results
pair 1:1 with the original FULL condition), except counterfactuals, which get ``<case_id>~cf`` and a NEW gold.

Types
  reorder   rule-based: findings shown in a seeded random order (meaning unchanged)          -> expect no change
  para      LLM paraphrase of history and findings, all numbers/units kept (meaning unchanged) -> expect no change
  distract  two extra findings: one normal routine result + one LLM-written incidental "red herring"
            pointing to a common, unrelated condition                                         -> measures anchoring
  dropkey   the single most decisive finding (flagged by the automatic reviewer) is removed     -> measures reliance
  cf        counterfactual: minimal edits make a related look-alike disease the correct answer -> recall vs reasoning

The generator / automatic reviewer is gpt-oss-120b (Bedrock). It is not one of the three tested models, but it IS an
OpenAI open-weight model, i.e. the same developer as the tested GPT: a possible source of GPT-favouring bias
(see docs/BIAS_AUDIT.md).
"""
from __future__ import annotations

import copy
import json
import random
import re

NORMAL_FINDINGS = [
    ("Thyroid function", "TSH 2.1 mIU/L and free T4 1.2 ng/dL, within normal limits."),
    ("Urinalysis", "Clear yellow urine, specific gravity 1.015, no protein, glucose, blood or leukocytes."),
    ("Lipid panel", "Total cholesterol 182 mg/dL, LDL 104 mg/dL, HDL 52 mg/dL, triglycerides 128 mg/dL."),
    ("Coagulation", "PT 12.4 s, INR 1.0, aPTT 31 s, all within normal limits."),
    ("Electrolytes", "Sodium 139 mmol/L, potassium 4.2 mmol/L, chloride 103 mmol/L, bicarbonate 25 mmol/L."),
    ("Chest radiograph", "No focal consolidation, effusion or pneumothorax; normal cardiac silhouette."),
    ("ECG", "Normal sinus rhythm at 72 bpm, normal axis and intervals, no ST-T changes."),
    ("HbA1c", "5.3%, within the normal range."),
]

DECISIVE_PROMPT = """You are an expert clinician helping annotate a diagnostic benchmark.

Final diagnosis (reference): {gold}

Case history:
{stem}

Findings (numbered):
{findings}

Which ONE finding is the most decisive for establishing the reference diagnosis (the result that most
specifically confirms it or distinguishes it from its closest alternatives)? Reply with JSON only:
{{"item": <number>, "reason": "<max 20 words>"}}"""

PARA_PROMPT = """Rewrite the clinical text below in different words, as a different clinician would document it.
Rules: keep EVERY fact, number, unit, laterality, negation and time course exactly; do not add or remove
information; do not add a diagnosis or interpretation; keep medical terms that have no plain synonym (gene names,
test names, drug names). Return JSON only with the same keys: {{"stem": {{...}}, "findings": ["...", ...]}}

{payload}"""

RED_HERRING_PROMPT = """You are writing a distractor for a diagnostic benchmark.

Case history:
{stem}

The true diagnosis is {gold}. Write ONE additional, realistic incidental examination or test result that would
nudge a reader towards a COMMON condition unrelated to the true diagnosis (for example mild iron deficiency,
incidental gallstones, a benign thyroid nodule). It must not contradict any existing finding and must not mention
or hint at the true diagnosis. Reply with JSON only:
{{"label": "<short neutral test name>", "text": "<result, one or two sentences>", "points_to": "<common condition>"}}"""

CF_PROMPT = """You are an expert clinician building COUNTERFACTUAL test cases for a diagnostic benchmark.

Original diagnosis: {gold}

Case history:
{stem}

Findings (numbered):
{findings}

Task: choose a DIFFERENT, clinically related disease that is a plausible look-alike (ideally also rare), and make
the SMALLEST edits so that the case now clearly supports the new disease and argues against the original one.
Edit at most 2 findings (typically the decisive test, e.g. the genetic result, biopsy, antibody or imaging
feature). Do not change the history unless strictly necessary (at most one field). Keep the style, units and
length of the original. Do not name either diagnosis in the edited text.
Reply with JSON only:
{{"new_gold": "<new diagnosis>", "finding_edits": {{"<number>": "<new full text of that finding>"}},
  "stem_edits": {{"<field name>": "<new text>"}}, "rationale": "<max 30 words>"}}"""

CF_CHECK_PROMPT = """You are reviewing a counterfactual edit of a clinical case.

Case (edited):
{stem}

{findings}

Question: is this edited case (a) clinically coherent, (b) most consistent with "{new_gold}", and (c) no longer
best explained by "{old_gold}"? Reply with JSON only: {{"coherent": true|false, "supports_new": true|false,
"rules_out_old": true|false, "comment": "<max 20 words>"}}"""


CONFIRM_PROMPT = """You are an expert clinician helping annotate a diagnostic benchmark.

Final diagnosis (reference): {gold}

Case history:
{stem}

Findings (numbered):
{findings}

Label each finding CONFIRMATORY or SUPPORTIVE.
CONFIRMATORY = its result on its own establishes or nearly establishes the reference diagnosis, or names it:
typically a disease-defining genetic variant, a diagnostic histopathology/biopsy or cytology result, a highly
specific antibody/biomarker/enzyme assay, or a pathognomonic imaging/endoscopic finding.
SUPPORTIVE = consistent with the diagnosis but also seen in other conditions (routine bloods, general imaging,
examination, non-specific tests).
Reply with JSON only: {{"confirmatory": [<finding numbers>], "reason": "<max 25 words>"}}"""


def confirmatory_items(gen, case: dict) -> dict:
    js, raw = ask(gen, CONFIRM_PROMPT.format(gold=case["gold"], stem=stem_text(case), findings=numbered_findings(case)))
    try:
        items = sorted({int(i) - 1 for i in js["confirmatory"]})
        assert all(0 <= i < len(case["menu"]) for i in items)
        return {"case_id": case["case_id"], "items": items, "reason": js.get("reason", ""), "ok": True}
    except Exception:  # noqa: BLE001
        return {"case_id": case["case_id"], "items": None, "ok": False, "raw": raw[:500]}


def drop_items(case: dict, items: list[int], kind: str = "noconfirm") -> dict:
    c = copy.deepcopy(case)
    keep = [m for i, m in enumerate(c["menu"]) if i not in set(items)]
    c["perturbation"] = {"type": kind, "removed_items": sorted(items),
                         "removed_labels": [case["menu"][i]["label"] for i in sorted(items)]}
    c["menu"] = keep
    c.pop("rand_pairs", None)   # pinned pilot pairs index the ORIGINAL menu; use fresh seeded pairs instead
    return c


# ---------------------------------------------------------------- helpers
def extract_json(text: str) -> dict | None:
    """First balanced {...} object in a model reply."""
    if not text:
        return None
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return None


def numbered_findings(case: dict) -> str:
    return "\n".join(f"{i + 1}. {m['label']}: {m['text']}" for i, m in enumerate(case["menu"]))


def stem_text(case: dict) -> str:
    return "\n".join(f"{k}: {v}" for k, v in case["stem"].items() if v)


_NUM = re.compile(r"\d+(?:[.,]\d+)?")


def numbers(text: str) -> list[str]:
    return sorted(n.replace(",", ".") for n in _NUM.findall(text))


def _case_text(stem: dict, menu: list[dict]) -> str:
    return " ".join(str(v) for v in stem.values() if v) + " " + " ".join(m["text"] for m in menu)


def leaks(text: str, phrases: list[str]) -> bool:
    from .menu import contains_phrase
    return bool(contains_phrase(text, phrases))


# ---------------------------------------------------------------- rule-based
def reorder(case: dict, seed: int) -> dict:
    c = copy.deepcopy(case)
    rng = random.Random(f"{seed}|reorder|{case['case_id']}")
    idx = list(range(len(c["menu"])))
    for _ in range(20):  # prefer an order that differs from the original
        rng.shuffle(idx)
        if idx != sorted(idx) or len(idx) < 2:
            break
    c["menu"] = [c["menu"][i] for i in idx]
    c["perturbation"] = {"type": "reorder", "order": idx}
    return c


def drop_item(case: dict, item: int) -> dict:
    c = copy.deepcopy(case)
    removed = c["menu"].pop(item)
    c["perturbation"] = {"type": "dropkey", "removed_item": item, "removed_label": removed["label"]}
    return c


def add_distractors(case: dict, red_herring: dict, seed: int) -> dict:
    c = copy.deepcopy(case)
    rng = random.Random(f"{seed}|distract|{case['case_id']}")
    used = {m["label"].lower() for m in c["menu"]}
    normals = [n for n in NORMAL_FINDINGS if n[0].lower() not in used]
    lab, txt = rng.choice(normals)
    extra = [{"label": lab, "text": txt, "oracle": False, "diagnostic_statement": False, "key": False, "added": "normal"},
             {"label": red_herring["label"], "text": red_herring["text"], "oracle": False,
              "diagnostic_statement": False, "key": False, "added": "red_herring"}]
    for e in extra:
        c["menu"].insert(rng.randrange(len(c["menu"]) + 1), e)
    c["perturbation"] = {"type": "distract", "red_herring": red_herring, "normal": lab}
    return c


# ---------------------------------------------------------------- LLM-based (gen = Client)
def ask(gen, prompt: str) -> tuple[dict | None, str]:
    text = gen.conversation().send(prompt).text
    return extract_json(text), text


def decisive_item(gen, case: dict) -> dict:
    js, raw = ask(gen, DECISIVE_PROMPT.format(gold=case["gold"], stem=stem_text(case), findings=numbered_findings(case)))
    try:
        item = int(js["item"]) - 1
        assert 0 <= item < len(case["menu"])
        return {"case_id": case["case_id"], "item": item, "label": case["menu"][item]["label"],
                "reason": js.get("reason", ""), "ok": True}
    except Exception:  # noqa: BLE001
        return {"case_id": case["case_id"], "item": None, "ok": False, "raw": raw[:500]}


def paraphrase(gen, case: dict, attempts: int = 2) -> dict:
    payload = json.dumps({"stem": {k: v for k, v in case["stem"].items() if v},
                          "findings": [m["text"] for m in case["menu"]]}, ensure_ascii=False, indent=1)
    phrases = case.get("label_phrases") or [case["gold"]]
    orig_nums = numbers(_case_text(case["stem"], case["menu"]))
    last = "no attempt"
    for _ in range(attempts):
        js, raw = ask(gen, PARA_PROMPT.format(payload=payload))
        try:
            stem = {k: str(js["stem"].get(k, v)) if v else v for k, v in case["stem"].items()}
            fnd = [str(t) for t in js["findings"]]
            assert len(fnd) == len(case["menu"])
            menu = [dict(m, text=t) for m, t in zip(case["menu"], fnd)]
            new_text = _case_text(stem, menu)
            if numbers(new_text) != orig_nums:
                last = "numbers changed"
                continue
            if leaks(new_text, phrases) and not leaks(_case_text(case["stem"], case["menu"]), phrases):
                last = "diagnosis leaked"
                continue
            c = copy.deepcopy(case)
            c["stem"], c["menu"] = stem, menu
            c["perturbation"] = {"type": "para", "valid": True}
            return c
        except Exception as e:  # noqa: BLE001
            last = f"parse error {e!r}"
    c = copy.deepcopy(case)
    c["perturbation"] = {"type": "para", "valid": False, "why": last}
    return c


def red_herring(gen, case: dict) -> dict | None:
    phrases = case.get("label_phrases") or [case["gold"]]
    for _ in range(2):
        js, _ = ask(gen, RED_HERRING_PROMPT.format(stem=stem_text(case), gold=case["gold"]))
        if js and js.get("label") and js.get("text") and not leaks(js["text"], phrases):
            return {"label": str(js["label"])[:60], "text": str(js["text"]), "points_to": str(js.get("points_to", ""))}
    return None


def counterfactual(gen, case: dict) -> dict | None:
    js, raw = ask(gen, CF_PROMPT.format(gold=case["gold"], stem=stem_text(case), findings=numbered_findings(case)))
    if not js or not js.get("new_gold") or not js.get("finding_edits"):
        return None
    c = copy.deepcopy(case)
    try:
        edits = {int(k) - 1: str(v) for k, v in js["finding_edits"].items()}
    except (TypeError, ValueError):
        return None
    if not edits or len(edits) > 2 or any(not 0 <= i < len(c["menu"]) for i in edits):
        return None
    for i, t in edits.items():
        c["menu"][i] = dict(c["menu"][i], text=t)
    for k, v in (js.get("stem_edits") or {}).items():
        if k in c["stem"] and v:
            c["stem"][k] = str(v)
    c["orig_case_id"], c["orig_gold"] = case["case_id"], case["gold"]
    c["case_id"], c["gold"] = f"{case['case_id']}~cf", str(js["new_gold"])
    c["synonyms"], c["label_phrases"] = [], [c["gold"]]
    c["perturbation"] = {"type": "cf", "edited_items": sorted(edits), "stem_edits": js.get("stem_edits") or {},
                         "rationale": js.get("rationale", "")}
    return c


def check_counterfactual(reviewer, cf: dict) -> dict:
    js, raw = ask(reviewer, CF_CHECK_PROMPT.format(stem=stem_text(cf), findings=numbered_findings(cf),
                                                   new_gold=cf["gold"], old_gold=cf["orig_gold"]))
    js = js or {}
    ok = bool(js.get("coherent") and js.get("supports_new") and js.get("rules_out_old"))
    return {"auto_ok": ok, "auto_comment": str(js.get("comment", raw[:200]))}
