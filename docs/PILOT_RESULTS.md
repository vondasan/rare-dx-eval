# Pilot results (30 cases × FULL / SEL / RAND × 1 repeat, 2026-11-24)

> **Current numbers = the three-system section at the top** (3-family judge panel). The per-system sections
> further down were scored by a single Claude judge and are kept for the record; they are superseded.

## Three-system comparison (3-family judge panel, provisional)
Systems (all mid-tier, budget decision, DEVIATIONS #6–8): Claude Sonnet 5.5 (Bedrock), `gpt-5.4-mini` (OpenAI proxy),
`gemini-3.5-flash` (Gemini proxy); effort/thinking "medium" for all; no search. Scoring: tier 1 exact synonyms
(14 pairs) + blinded judge panel (Claude, GPT, Gemini; low effort) on 429 pairs. **105 split pairs are scored by
panel majority** (`06_analyze.py --provisional-majority`) until two humans review them (`results/scoring/review_R1.csv`,
`review_R2.csv`: 154 pairs = 105 split + 15% audit of unanimous pairs).

| Condition | GPT-5.4-mini top-1 / top-3 | Gemini-3.5-flash top-1 / top-3 | Claude Sonnet 5.5 top-1 / top-3 |
|---|---|---|---|
| FULL | 93% / 93% | 93% / 93% | 90% / 100% |
| SEL | 97% / 97% | 83% / 90% | 87% / 93% |
| RAND | 60% / 63% | 63% / 70% | 60% / 73% |

Selection gain H2 (SEL − RAND, top-1, paired bootstrap, Holm): **GPT +36.7 [+20.0, +53.3]**, **Claude +26.7
[+10.0, +43.3]**, **Gemini +20.0 [+3.3, +36.7]** (all p_holm < 0.05). Full tables/figures: `results/out/`.

* **All three are at ceiling in FULL (90–93% top-1).** With 30 cases no between-system difference is significant.
  The study's information is in SEL vs RAND (and, later, OE vs these models in SEL).
* **Selection behaviour converges.** All three chose the identical pair in 13/30 cases; every pair of systems shared
  at least one finding in 29/30. Genetics or biopsy was in the pair for 18–22/30 cases (threat T5).
* **Gemini's SEL misses come from weak choices** (e.g. "Physical examination + Imaging", "Blood tests + Hormone
  levels") rather than misreading good evidence, a selection failure that the H3 decomposition is meant to pick up.
* **Judge panel diagnostics** (`results/out/judge_panel.md`): pairwise agreement 80–86% (Cohen κ 0.70–0.78);
  Match share 23–28% per judge; **no self-preference detected**. Each judge's Match rate on its own family's answers
  is within ±3 points of the other judges' rate on the same pairs (Claude −1.0, GPT −2.9, Gemini +2.3).
  Moving from the single Claude judge to the panel changed top-1 by at most +4 points (e.g. Claude SEL 83 → 87,
  GPT SEL 93 → 97), consistent with the single judge being slightly over-strict.

| Cost (pilot + scoring) | Claude quota | OpenAI quota | Gemini quota |
|---|---|---|---|
| Spent today | ≈ $1.26 | ≈ $1.31 | ≈ $2.84 |
| Remaining (2026-11-24) | $138.56 | $298.69 | $297.16 |

Projected main arm (900 conversations each): Claude ≈ $3.5, GPT ≈ $6.5, Gemini ≈ $18 (Gemini's SEL turn resends a
long thought history, so its input per SEL job is ~4× the others').

### Next steps (ranked by value ÷ effort)
1. **Human review of the 154 pilot pairs** (two raters, ~1 h each; `review_R1.csv`/`review_R2.csv` → `05_score.py import`).
   This finalises the pilot and calibrates the panel (agreement must be ≥ 0.90, ANALYSIS_PLAN 4.3).
2. **Curate key findings + menus and freeze** the 100-case set (`menu_review.csv`), incl. the 4 leak-flagged pilot cases.
   Needed before any main-arm run; it also lets key-hit lift be computed on all cases instead of 10.
3. **Main arm, all three APIs** (≈ $28 total across three separate quotas, ≈ 2–3 h wall-clock each).
4. Search-parity arm for GPT + Gemini (FULL + SEL, 1 repeat).
5. OpenEvidence collection once access lands (decision gate Dec 2).

---

# Pilot results: Claude (Sonnet 5.5), single-judge scoring (superseded)

**Run:** 2026-11-24 · `us.anthropic.claude-sonnet-5-5` via the HUIT API Portal Bedrock gateway (API reports
`claude-sonnet-5-5`), effort `medium`, no search · 30 pilot cases × FULL / SEL / RAND × 1 repeat = 90 conversations ·
case file `data/curation/cases_draft.jsonl` (pilot cases are pinned verbatim, so their prompts equal the legacy sheet).
Raw records: `results/raw/Claude_main.jsonl` · scoring state: `results/scoring/pairs.json` · tables: `results/out/`.

> **Provisional scoring.** Tier 1 (exact synonym, 9 of 210 unique pairs) + tier 2 with **Claude as the only judge**,
> because GPT/Gemini are not connected yet. Claude judging Claude risks self-preference. All verdicts must be
> re-judged by the 3-family panel, and split/doubtful ones reviewed by humans, before any number is reported as final.

## Process
| Metric | Value |
|---|---|
| Conversations completed | 90/90, 0 API errors |
| Format re-asks / unparseable | 0 / 0 |
| Refusals | 0 |
| Valid SEL selections | 30/30 |
| Latency per turn | mean 1.7 s, max 5.0 s |
| Cost | ≈ $0.34 for the runs + ≈ $0.45 for single-judge scoring (HUIT quota $139.81 → $139.02) |

## Accuracy (95% bootstrap CI over 30 cases, 10,000 resamples)
| Condition | Top-1 | Top-3 |
|---|---|---|
| FULL | 87% (73–97) | 97% (90–100) |
| SEL | 83% (70–97) | 90% (77–100) |
| RAND | 63% (47–80) | 73% (57–87) |

* **Selection gain (H2, Claude): +20.0 points (95% CI +6.7 to +36.7), p = 0.003.** Choosing two findings beats two
  random ones, and SEL comes close to FULL (−3 points).
* **Key-hit lift:** where a key finding was auto-flagged (10 cases), Claude's pair contained it 80% of the time vs 44%
  expected by chance (+36 points). Most menus still lack curated key flags.
* Claude picked **genetics or biopsy/histopathology in 19 of 30 SEL pairs**, confirming threat T5: selection often means
  "pick the decisive test".

## Errors (top-1 not Match)
* Consistently hard: RD-007 (T-ALL vs mixed-phenotype leukemia, same KMT2A fusion), RD-030 (follicular cholangitis),
  RD-053 (vitelliform dystrophy), RD-092 (cemento-osseous dysplasia vs sclerosing osteomyelitis).
* RAND failures mostly came from uninformative pairs (e.g. physical exam + blood tests).
* **Judge strictness, likely over-strict.** RD-053 SEL ("adult-onset foveomacular vitelliform dystrophy with …")
  was scored Partial, and RD-069 SEL ("Coxiella burnetii (Q fever) prosthetic valve endocarditis", gold "chronic Q fever …")
  was scored Partial. Under the rubric both arguably name the principal entity → Match. Human review will likely
  raise SEL/FULL accuracy slightly.

## Implications for the full study
1. Ceiling effect: FULL top-1 is 87% with Sonnet. Differences between systems in FULL will be small, so the selection
   contrasts (H2/H3) carry the study.
2. Curate key findings before the main run so key-hit lift can be computed on all cases.
3. The judge prompt or panel needs a calibration check against humans on these 210 pairs. They are a good audit set.
4. Cost per Claude conversation ≈ $0.004; judging costs more than expected (≈ $0.002 per pair per judge).

## GPT live test (not the pilot): 5 cases × 3 conditions, 2026-11-24
`gpt-5.5` via the HUIT OpenAI proxy (returns `gpt-5.5-2026-04-23`), reasoning effort medium. 15/15 completed, 0 re-asks,
0 unparseable. Top-1 plausibly correct in 15/15 (6 exact matches; the rest need the judge, e.g. "Systemic AL-lambda
light-chain amyloidosis", "HPGD-related primary hypertrophic osteoarthropathy"). Latency mean 10.6 s, max 55.1 s (vs
1.7 s for Sonnet). Output is ~94% reasoning tokens. Cost ≈ $0.025/conversation (OpenAI quota $300 → $299.60) →
projected ≈ $23 for the 900-conversation main arm and ≈ $6 + search fees for the search arm.

---

# Pilot results: GPT (gpt-5.4-mini), single-judge scoring (superseded)

**Run:** 2026-11-24 · `gpt-5.4-mini` via the HUIT OpenAI proxy v2 (returns `gpt-5.4-mini-2026-03-17`), reasoning effort
`medium`, no search · same 30 pilot cases, prompts and random pairs as Claude · 90 conversations ·
raw records `results/raw/GPT_main.jsonl`. Chosen over gpt-5.5 for budget (DEVIATIONS #7).

## Process
| Metric | Value |
|---|---|
| Conversations completed | 90/90, 0 API errors |
| Format re-asks / unparseable / refusals | 0 / 0 / 0 |
| Valid SEL selections | 30/30 |
| Latency per turn | mean 7.6 s, max 27.9 s |
| Tokens per conversation (in / out) | FULL 383 / 929 · SEL 599 / 2,325 · RAND 255 / 1,269 (out is ~97% hidden reasoning) |
| Cost | ≈ $0.63 OpenAI quota ($299.59 → $298.96) + ≈ $0.30 Claude quota for judging 136 new pairs |

Note: mini produces **about twice as many output tokens as gpt-5.5** (more reasoning), but its price per token is
~6× lower, so it is ≈ 4× cheaper per conversation (≈ $0.007 vs ≈ $0.025). Projected main arm (900): ≈ $6.5.

## Accuracy (provisional; same single Claude judge as above, 95% bootstrap CI over 30 cases)
| Condition | GPT top-1 | GPT top-3 | Claude top-1 | GPT − Claude top-1 (paired) |
|---|---|---|---|---|
| FULL | 90% (77–100) | 93% (83–100) | 87% | +3.3 (−10.0 to +16.7) |
| SEL | 93% (83–100) | 93% (83–100) | 83% | +10.0 (0.0 to +20.0) |
| RAND | 60% (43–77) | 63% (47–80) | 63% | −3.3 (−13.3 to +6.7) |

* **Selection gain (H2, GPT): +33.3 points (95% CI +16.7 to +50.0), p < 0.001** (Claude: +20.0).
* GPT and Claude chose the identical pair in 15/30 cases. GPT's pair contained genetics or biopsy in 20/30 (Claude 19/30).
* Key-hit lift on the 10 auto-flagged cases: 80% observed vs 44% chance, the same as Claude.
* **Judge over-strictness again:** GPT top-1 misses in FULL/SEL are RD-046, RD-053, RD-069. RD-053 SEL ("Adult-onset
  foveomacular vitelliform dystrophy") and both RD-069 answers ("Chronic Q fever ... endocarditis due to Coxiella burnetii")
  name the gold entity and should probably be Match; this affects both systems similarly. RD-046 FULL ("familial
  glucocorticoid deficiency type 2 (TBX19-related isolated ACTH deficiency)") is a genuine mislabel / Partial.
* With 30 cases, GPT and Claude are statistically indistinguishable in every condition; both near ceiling in FULL.


---

# Gemini (gemini-3.5-flash): process
90/90 completed, 0 API errors, 0 re-asks, 0 refusals, 30/30 valid SEL selections. Returned model `gemini-3.5-flash`.
Latency per turn mean 7.8 s, max 16.2 s. Tokens per conversation (in / out incl. thinking): FULL 378 / 1,626 ·
SEL 2,150 / 2,788 · RAND 255 / 1,726. Gemini quota $299.99 → $298.21 (≈ $1.79), implying ≈ $1.5 / $9 per Mtok
(now in config). REST transport via the HUIT proxy: `src/raredx/clients/gemini_client.py`.
