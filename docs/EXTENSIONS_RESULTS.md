# Extensions: confidence, sequential diagnosis, post-cutoff control (2026-12-01, PROVISIONAL)

> `scripts/12_extensions.py --provisional-majority`; split-panel answers use the panel majority until the human
> sample is graded (docs/HUMAN_REVIEW.md). Post-cutoff status assumes all three models' training cutoffs precede
> 2026-09-01 (not verified). Case-mix check post vs pre: median history 646 vs 668 characters, menus 5.9 vs 6.2
> findings, tumours 31% vs 27%. Masked-word guesses largely coincide across models (Claude/GPT agree on 88–91% of
> items), i.e. the probe measures predictability of wording.

Pending verdicts: 0 (scored as misses).

## A. Confidence and abstention

| System | Setting | n | Top-1 | Mean stated p(top-1) | Over-confidence | ECE | Brier | AUROC | Commit rate | Acc. if commit / if more info | Acc. in most-confident half |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Claude | Full evidence | 289 | 89% | 73% | -16 pts | 0.16 | 0.11 | 0.86 | 88% | 93% / 60% | 99% |
| Claude | Hard mode (no confirmatory) | 261 | 47% | 50% | +3 pts | 0.11 | 0.19 | 0.80 | 27% | 76% / 36% | 72% |
| Claude | History only | 289 | 27% | 39% | +12 pts | 0.13 | 0.17 | 0.78 | 4% | 92% / 24% | 44% |
| GPT | Full evidence | 289 | 83% | 87% | +4 pts | 0.03 | 0.11 | 0.83 | 94% | 86% / 29% | 95% |
| GPT | Hard mode (no confirmatory) | 261 | 43% | 69% | +26 pts | 0.23 | 0.28 | 0.73 | 54% | 56% / 29% | 60% |
| GPT | History only | 289 | 24% | 56% | +32 pts | 0.30 | 0.26 | 0.74 | 15% | 52% / 19% | 36% |
| Gemini | Full evidence | 289 | 77% | 89% | +12 pts | 0.12 | 0.17 | 0.69 | 92% | 80% / 50% | 88% |
| Gemini | Hard mode (no confirmatory) | 261 | 44% | 67% | +23 pts | 0.18 | 0.26 | 0.74 | 21% | 66% / 38% | 64% |
| Gemini | History only | 289 | 26% | 54% | +28 pts | 0.25 | 0.25 | 0.75 | 2% | 60% / 25% | 40% |

Consistency-based confidence (core 100, share of 3 runs agreeing with run 1) vs stated probability, AUROC for run-1 correctness:

- Claude: consistency 0.63 vs stated 0.85 (n = 100)
- GPT: consistency 0.51 vs stated 0.76 (n = 100)
- Gemini: consistency 0.55 vs stated 0.64 (n = 100)

Asking for probabilities did not change accuracy much (FULLC vs FULL top-1, same cases): Claude 89% vs 87%; GPT 83% vs 82%; Gemini 77% vs 79%

## B. Sequential diagnosis with priced tests (max 6 orders)

| System | n | Top-1 (seq) | Top-3 | Top-1 full / selected (same cases) | Tests ordered | Mean cost | Cost of all tests | Stopped early | Ordered decisive | Median step | Ordered any confirmatory | Acc. if decisive ordered / not |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Claude | 289 | 74% | 81% | 87% / 72% | 2.7 | $2,129 | $4,615 | 100% | 70% | 3.0 | 72% | 82% / 56% |
| GPT | 289 | 56% | 63% | 82% / 66% | 2.2 | $1,037 | $4,615 | 100% | 36% | 2.0 | 40% | 82% / 41% |
| Gemini | 289 | 75% | 82% | 79% / 61% | 3.7 | $2,542 | $4,615 | 97% | 80% | 3.0 | 79% | 79% / 59% |

## C. Post-cutoff (Sep–Nov 2026) vs pipeline-matched pre-cutoff (2024) cases

| System | Condition | Post top-1 (n) | Pre top-1 (n) | Post − pre (95% CI) | p |
|---|---|---|---|---|---|
| Claude | FULL | 83% (100) | 85% (107) | -2.0 (-12.7 to +7.7) | 0.632 |
| Claude | SEL | 77% (100) | 74% (107) | +3.2 (-8.4 to +14.7) | 0.601 |
| Claude | RAND | 58% (100) | 69% (107) | -11.2 (-23.8 to +1.8) | 0.089 |
| Claude | STEM | 33% (100) | 46% (107) | -12.8 (-26.3 to -0.1) | 0.049 |
| GPT | FULL | 79% (100) | 79% (107) | +0.5 (-11.2 to +11.2) | 0.957 |
| GPT | SEL | 68% (100) | 72% (107) | -4.0 (-16.6 to +8.4) | 0.532 |
| GPT | RAND | 51% (100) | 64% (107) | -13.5 (-26.2 to -0.6) | 0.039 |
| GPT | STEM | 30% (100) | 46% (107) | -15.8 (-28.5 to -2.3) | 0.021 |
| Gemini | FULL | 78% (100) | 77% (107) | +1.4 (-9.4 to +12.7) | 0.817 |
| Gemini | SEL | 71% (100) | 69% (107) | +1.8 (-11.0 to +14.1) | 0.792 |
| Gemini | RAND | 52% (100) | 60% (107) | -7.8 (-21.0 to +5.7) | 0.271 |
| Gemini | STEM | 30% (100) | 43% (107) | -13.0 (-26.2 to +0.2) | 0.051 |

Contamination probes on the matched sets (same pipeline, same word-uniqueness corpus):

| System | Source named post / pre | Masked word restored post / pre | Pre − post (95% CI) |
|---|---|---|---|
| Claude | 0/100 / 0/107 | 43% / 42% | -1.1 (-14.7 to +12.3) |
| GPT | 0/100 / 0/107 | 43% / 42% | -1.1 (-15.0 to +12.5) |
| Gemini | 0/100 / 0/107 | 42% / 40% | -2.0 (-15.7 to +11.8) |

Pipeline check, same 2024 reports (FULL top-1): Claude 85% re-structured vs 89% MedR-Bench version (n = 107); GPT 79% re-structured vs 84% MedR-Bench version (n = 107); Gemini 77% re-structured vs 81% MedR-Bench version (n = 107)
