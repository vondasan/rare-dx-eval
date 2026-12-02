# Main-arm results: 3 general models × 100 cases × FULL / SEL / RAND × 3 repeats (2026-11-30)

> **INTERIM.** Scoring = tier 1 exact match (46 pairs) + 3-family blinded judge panel. 2,121 pairs unanimous;
> **697 split pairs are scored by panel majority** (`06_analyze.py --provisional-majority`) and **2 three-way
> splits (RD-055, RD-062) count as misses** (`--allow-pending`) until two humans review them
> (`results/scoring/review_R1.csv`, `review_R2.csv`: 1,015 pairs = splits + 15% audit). Case set frozen
> **without human curation** (DEVIATIONS #9). OpenEvidence not yet collected, so H1/H3 are not estimable.

## Run
| System | Model (API-reported) | Records | Parse OK | Re-asks | Refusals | Valid SEL picks | Cost (runs) |
|---|---|---|---|---|---|---|---|
| Claude | `claude-sonnet-5-5` | 900 | 100% | 0 | 0 | 100% | ≈ $3.05 |
| GPT | `gpt-5.4-mini-2026-03-17` | 900 | 100% | 0 | 0 | 100% | ≈ $6.52 |
| Gemini | `gemini-3.5-flash` | 900 | 100% | 0 | 0 | 100% | ≈ $15.98 |

Pilot repeat-1 records (270) were reused; 2,430 new conversations, 0 API failures. Judge panel ≈ $12.7
(Claude ≈ $5.3, GPT ≈ $1.6, Gemini ≈ $5.9). Total today ≈ $38. HUIT quota left: Claude $119.94,
OpenAI $290.62, Gemini $275.28.

## Accuracy (case-level, 95% bootstrap CI, 100 cases)
| Condition | GPT-5.4-mini top-1 / top-3 | Gemini-3.5-flash top-1 / top-3 | Claude Sonnet 5.5 top-1 / top-3 |
|---|---|---|---|
| FULL | 86% (80–92) / 90% | 81% (73–88) / 89% | **91% (85–96)** / 95% |
| SEL | 71% (63–78) / 78% | 68% (60–77) / 77% | **79% (72–86)** / 85% |
| RAND | 57% (49–64) / 64% | 54% (46–61) / 64% | 62% (55–69) / 70% |

## H2: selection gain (SEL − RAND, top-1, paired bootstrap 10,000, Holm)
| System | Estimate | 95% CI | p_holm |
|---|---|---|---|
| GPT | +14.3 pts | +6.3, +22.7 | 0.001 |
| Gemini | +14.7 pts | +7.0, +22.7 | < 0.001 |
| Claude | +17.0 pts | +9.0, +24.7 | < 0.001 |

All three models choose evidence that is informative. The selection gains are similar (CIs overlap heavily);
no between-model difference in selection gain is supported at n = 100 (MDE ≈ 13–15 pts).

**Robust to the pre-specified sensitivity analyses** (`results/out/sensitivity_*.csv`):
Partial counted as match: +12.3 / +16.3 / +15.7 (GPT / Gemini / Claude), all significant. Repeat 1 only: +14 / +18 / +17,
all significant. **Non-pilot 70 cases only:** +10.0 (p_holm = 0.051) / +14.8 / +12.4. GPT's gain is borderline on the new cases.

## Other findings
* **Information shortfall (FULL − SEL):** 12–15 pts for every model. Two findings recover most, but not all, of the
  benefit of the full workup.
* **S2 key-hit lift** (43 cases that have an auto-flagged key finding, 129 case-repeats): chosen pairs contain a key
  finding 66% (GPT), 73% (Gemini), 76% (Claude) of the time vs 45% by chance, a lift of +21 / +28 / +31 pts.
  Interesting: Gemini picks key findings more often than GPT but does not have a larger selection gain, which hints
  that its weaker FULL/SEL accuracy is interpretation, not selection. Treat as exploratory: keys are uncurated.
* **Consistency across 3 repeats** (Fleiss κ on correctness): FULL 0.66 (GPT) / 0.87 (Gemini) / 0.88 (Claude); RAND
  0.39–0.46 for all. GPT is the least stable (identical top-1 string in only 43% of FULL cases).
* **The pilot was optimistic.** Pilot SEL top-1 was 83–97%; on all 100 cases it is 68–79%. The 70 new cases are harder;
  quote the 100-case numbers.
* **Judge panel:** pairwise agreement 81–85% (Cohen κ 0.70–0.77); no self-preference (self − others −3.0 to +1.7 pts).

## Still to do before these numbers are final
1. Two humans rate `results/scoring/review_R1.csv` / `review_R2.csv` (1,015 blinded pairs each, ~4–6 h) →
   `05_score.py import` → `adjudicate` → `06_analyze.py` without the interim flags. Judge–human agreement must be ≥ 0.90.
2. Curate key findings + synonyms (scoring-side fields only; menus are frozen) to make S2 cover all 100 cases.
3. OpenEvidence collection (H1, H3), search-parity arm (S1), contamination probe: not run.

Full results package (REPORT.md + 17 CSVs incl. response- and case-level exports): `results/report/`
(`scripts/09_export_report.py --provisional-majority --allow-pending`). Tables and figures: `results/out/` (accuracy_main.md, contrasts_primary.csv, selection_key_hits.csv,
consistency.csv, process.csv, sensitivity_*.csv, judge_panel.md, fig_*.png). Pilot-only outputs were superseded.
