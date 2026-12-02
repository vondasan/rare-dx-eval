# Pre-specified analysis plan

Version 1.0, written 2026-11-24, **before** any study data were collected. Changes after the first non-pilot
response is collected must be logged in `DEVIATIONS.md` and labelled *post hoc* in the report.

## 1. Data
* Cases: `data/frozen/cases_v1.json` (100 cases; sha256 in `.sha256`).
* Responses: `results/raw/*.jsonl`, one record per `response_id = System|arm|case|condition|repeat`.
* Systems: OpenEvidence (OE), GPT, Gemini, Claude. Arms: `main` (all systems, FULL/SEL/RAND × 3 repeats),
  `search` (general models with web search, FULL/SEL × 1 repeat), optional `key`, `xsel:<System>`.

## 2. Outcomes
* **Top-1 correct** (primary): the first-ranked diagnosis has final verdict Match.
* **Top-3 correct** (key secondary): any of the 3 diagnoses is a Match.
* Unparseable / refused / invalid-selection responses count as **incorrect** (intention-to-treat).
* Partial counts as incorrect in the primary analysis (sensitivity: as correct).

## 3. Estimands and the primary family
Let `A(s,c)` be the mean over cases of the per-case mean (over repeats) top-1 accuracy for system s and condition c.

| ID | Estimand | Count |
|---|---|---|
| H1:g | A(OE,FULL) − A(g,FULL), g ∈ {GPT, Gemini, Claude} | 3 |
| H2:s | A(s,SEL) − A(s,RAND), s ∈ all 4 systems | 4 |
| H3:g | [A(OE,SEL) − A(OE,RAND)] − [A(g,SEL) − A(g,RAND)] | 3 |

Holm adjustment across these 10 tests (fewer if OE is missing). The two-sided bootstrap p-value is
2·min(P*(θ* ≤ 0), P*(θ* ≥ 0)).

## 4. Estimation
### 4.1 Confidence intervals
Paired percentile bootstrap over **cases**, B = 10,000, seed 42. Each resample draws case indices once and applies
them to every system × condition (paired). Complete-case: a case missing for any term of a contrast is dropped from
that contrast and the n is reported.

### 4.2 Secondary analyses
1. **Search parity (S1):** for each general model g with a search arm (GPT, Gemini; Claude on Bedrock has no web search) and condition ∈ {FULL, SEL}: A(g_search) − A(g_main, repeat 1)
   and A(OE) − A(g_search).
2. **Key-hit lift (S2):** among valid SEL selections, the observed share containing ≥ 1 curated key finding vs the
   expectation under uniform random choice, `1 − C(n−k,2)/C(n,2)` averaged over the same responses. Bootstrap CI over cases.
3. **Consistency:** share of cases whose normalized top-1 string is identical across repeats; Fleiss κ of
   top-1 correctness across repeats; per system × condition.
4. **Process:** re-ask rate, unparseable rate, refusal rate, valid-selection rate, source-retrieval rate.
5. **Stratified selection gain** (descriptive): by menu size (4–5 vs ≥ 6) and by oracle-item presence.
6. **Optional arms:** KEY: A(s,KEY) vs A(s,SEL). XSEL: interpreter × selector table of top-1 accuracy.

### 4.3 Scoring procedure (fixed before the data)
Tier 1 exact synonym match → tier 2 blinded panel of three LLM judges (one per family, low effort, majority) →
tier 3 two blinded human raters on every non-unanimous pair + a 15% seeded audit of unanimous pairs; disagreements
are adjudicated by a third person. If judge-majority vs human agreement on the audit is **< 0.90**, all judged pairs
receive human review. Cohen's κ (human–human) and per-judge agreement are reported.

## 5. Missing data
API failures are retried until a valid record exists. For OE, if repeats are incomplete, per-case means use the
available repeats. If OE covers < 100 cases, the OE contrasts use the covered cases (paired, complete-case) and the
n is reported.

## 6. Sensitivity analyses (all pre-specified)
1. Partial counted as Match.
2. Excluding responses flagged `source_retrieved` (citations contain the PMC ID or a title similarity ≥ 0.85).
3. Repeat 1 only.
4. Non-pilot cases only (the pilot cases were exposed earlier and include 4 leak-flagged stems).
5. Excluding cases flagged by any model in the contamination probe.
6. Cases whose principal gold entity is itself rare (`gold_is_rare = True`).
7. Exact McNemar on per-case majority-vote correctness, for H1.

## 7. Power
A Monte-Carlo simulation (`scripts/08_power.py`; probit model, case-difficulty SD 1.5, between-system correlation 0.6,
3 repeats, base accuracy 55%) gives power ≈ 0.60 for +10 points and ≈ 0.95 for +15 points with 100 cases.
H3 (difference of differences) has roughly half the precision. Results are reported as estimates with CIs. A
non-significant contrast is described as "inconclusive", never as "no difference".

## 8. Disagreement review (qualitative)
About 20 cases where OE and the best general model (by FULL top-1) differ in top-1 correctness under SEL. Two
reviewers classify each as: selection failure (no key finding chosen) / interpretation failure (key finding chosen,
wrong dx) / label problem / format problem. Reported as counts with examples.
