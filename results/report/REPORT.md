# Rare-disease diagnosis: results report (2026-11-30)

> **INTERIM.** Split judge-panel verdicts are scored by panel majority and pairs without a majority count as misses until the blinded human review is imported. Numbers can still move by a few points.

**Design:** 100 MedR-Bench rare-disease cases × FULL, SEL, RAND × 3 repeats × 3 general models (GPT, Gemini, Claude); no web search. Unit of inference = case (repeats averaged), paired bootstrap (10,000 resamples), Holm across the primary family. OpenEvidence not yet collected.

**Models (API-reported):** GPT = `gpt-5.4-mini-2026-03-17`, Gemini = `gemini-3.5-flash`, Claude = `claude-sonnet-5-5`

## 1. Accuracy

| Condition | GPT top-1 (95% CI) / top-3 | Gemini top-1 (95% CI) / top-3 | Claude top-1 (95% CI) / top-3 |
|---|---|---|---|
| FULL | 86% (80%–92%) / 90% | 81% (73%–88%) / 89% | 91% (85%–96%) / 95% |
| SEL | 71% (63%–78%) / 78% | 68% (60%–77%) / 77% | 79% (72%–86%) / 85% |
| RAND | 57% (49%–64%) / 64% | 54% (46%–61%) / 64% | 62% (55%–69%) / 70% |


![Top-1 accuracy](fig_top1.png)

## 2. Primary hypothesis H2: selection gain (SEL − RAND, top-1)

| Contrast | Estimate (pts) | 95% CI | p (Holm) |
|---|---|---|---|
| H2:GPT | +14.3 | +6.3 to +22.7 | 0.0006 |
| H2:Gemini | +14.7 | +7.0 to +22.7 | 0.0000 |
| H2:Claude | +17.0 | +9.0 to +24.7 | 0.0000 |


**Sensitivity analyses** (pre-specified):

| Analysis | Contrast | Estimate | 95% CI | Cases | p (Holm) |
|---|---|---|---|---|---|
| partial_as_match | H2:GPT | +12.3 | +4.7 to +20.0 | 100 | 0.0014 |
| partial_as_match | H2:Gemini | +16.3 | +10.0 to +23.0 | 100 | 0.0000 |
| partial_as_match | H2:Claude | +15.7 | +8.7 to +22.7 | 100 | 0.0000 |
| repeat1_only | H2:GPT | +14.0 | +3.0 to +25.0 | 100 | 0.0194 |
| repeat1_only | H2:Gemini | +18.0 | +8.0 to +28.0 | 100 | 0.0006 |
| repeat1_only | H2:Claude | +17.0 | +7.0 to +27.0 | 100 | 0.0024 |
| nonpilot_cases | H2:GPT | +10.0 | +0.0 to +20.0 | 70 | 0.0514 |
| nonpilot_cases | H2:Gemini | +14.8 | +5.2 to +24.3 | 70 | 0.0048 |
| nonpilot_cases | H2:Claude | +12.4 | +2.9 to +21.9 | 70 | 0.0216 |


![Contrasts](fig_contrasts.png)

## 3. Secondary S2: selection quality without interpretation (key-hit lift)

| System | Chosen pair has key finding | Chance | Lift (pts) | SEL responses |
|---|---|---|---|---|
| GPT | 66% | 45% | +21.4 | 129 |
| Gemini | 73% | 45% | +28.3 | 129 |
| Claude | 76% | 45% | +31.4 | 129 |


Keys are auto-flagged (uncurated) and exist for only a subset of cases: exploratory.

## 4. Exploratory (not pre-specified)

**Between-system top-1 differences** (paired bootstrap; Holm within this exploratory family):

| Condition | Contrast | Est. (pts) | 95% CI | p (Holm) |
|---|---|---|---|---|
| FULL | GPT - Gemini (top-1) | +5.3 | -0.3 to +11.3 | 0.283 |
| FULL | GPT - Claude (top-1) | -4.3 | -11.0 to +2.7 | 0.637 |
| FULL | Gemini - Claude (top-1) | -9.7 | -17.7 to -1.7 | 0.138 |
| SEL | GPT - Gemini (top-1) | +2.7 | -5.0 to +10.7 | 0.637 |
| SEL | GPT - Claude (top-1) | -8.0 | -16.0 to +0.0 | 0.263 |
| SEL | Gemini - Claude (top-1) | -10.7 | -19.7 to -1.7 | 0.141 |
| RAND | GPT - Gemini (top-1) | +3.0 | -1.3 to +8.0 | 0.637 |
| RAND | GPT - Claude (top-1) | -5.3 | -10.3 to -0.7 | 0.179 |
| RAND | Gemini - Claude (top-1) | -8.3 | -14.0 to -3.0 | 0.014 |


**Information shortfall** (FULL − SEL, top-1): GPT +15.3 [+9.3, +22.0]; Gemini +12.7 [+7.0, +18.7]; Claude +11.7 [+4.7, +19.3]


**Selection agreement between systems** (same case and repeat): GPT vs Gemini: identical pair 59%, ≥ 1 shared finding 97%; GPT vs Claude: identical pair 53%, ≥ 1 shared finding 97%; Gemini vs Claude: identical pair 56%, ≥ 1 shared finding 97%


**Most-chosen evidence categories in SEL** (share of SEL responses that revealed it):

| Category | GPT | Gemini | Claude |
|---|---|---|---|
| Biopsy / histopathology | 35% | 37% | 36% |
| Physical examination | 18% | 20% | 21% |
| Blood tests | 20% | 18% | 15% |
| MRI | 19% | 17% | 15% |
| Genetic testing | 17% | 12% | 17% |
| CT | 12% | 11% | 13% |
| Ultrasound | 11% | 10% | 8% |
| Other investigations | 5% | 10% | 7% |


**Repeat consistency** (Fleiss κ on correctness across 3 repeats):

| System | FULL | SEL | RAND |
|---|---|---|---|
| GPT | 0.66 | 0.66 | 0.46 |
| Gemini | 0.87 | 0.80 | 0.45 |
| Claude | 0.88 | 0.70 | 0.39 |


**Hardest cases:** 3 cases were missed by every system in FULL (all repeats). The 15 lowest-accuracy cases are in `hardest_cases.csv` (candidates for the error review).

## 5. Process, scoring and cost

| System | Responses | Unparseable | Re-asked | Refused | Valid SEL picks | Est. cost |
|---|---|---|---|---|---|---|
| Claude | 900 | 0% | 0% | 0% | 100% | $3.39 |
| GPT | 900 | 0% | 0% | 0% | 100% | $7.16 |
| Gemini | 900 | 0% | 0% | 0% | 100% | $17.17 |


**Verdict sources** (diagnosis slots scored): judge_unanimous 5,577, judge_majority_provisional 1,898, auto 623, pending 2. Judge-panel diagnostics: `judge_panel.md`.

## 6. Files in this folder

| File | Contents |
|---|---|
| `responses_scored.csv` | one row per response: answers, per-dx verdicts and their source, top-1/top-3, revealed findings |
| `case_level_long.csv / case_level_wide.csv` | per-case accuracy (mean over repeats), the unit of inference |
| `hardest_cases.csv` | 15 lowest-accuracy cases (for qualitative error review) |
| `accuracy_main.csv, contrasts_primary.csv, sensitivity_h2.csv` | pre-specified tables |
| `selection_key_hits.csv, consistency.csv, process.csv` | secondary / process tables |
| `exploratory_*.csv` | between-system contrasts, FULL−SEL, organ systems, chosen categories, selection agreement |
| `cost_by_system.csv, verdict_sources.csv, judge_panel.md` | cost and scoring provenance |
| `fig_*.png` | figures |
