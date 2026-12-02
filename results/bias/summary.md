# Model-specific bias checks

## A. Answer length: original vs rule-shortened core answers (top-1, repeat 1, 289 cases)

| Condition | System | Original | Shortened | Δ (95% CI) | Strict rule: original → shortened |
|---|---|---|---|---|---|
| FULL | Claude | 87.2% | 75.1% | -12.1 (-15.9 to -8.3) | 81.3% → 70.9% |
| FULL | GPT | 82.4% | 78.9% | -3.5 (-5.9 to -1.4) | 81.0% → 77.9% |
| FULL | Gemini | 78.5% | 76.8% | -1.7 (-3.5 to -0.3) | 74.0% → 72.3% |
| SEL | Claude | 72.0% | 64.4% | -7.6 (-11.1 to -4.5) | 68.2% → 60.9% |
| SEL | GPT | 66.1% | 63.0% | -3.1 (-5.2 to -1.4) | 63.7% → 60.9% |
| SEL | Gemini | 61.2% | 60.2% | -1.0 (-2.4 to +0.0) | 57.8% → 56.7% |
| RAND | Claude | 59.9% | 52.9% | -6.9 (-10.0 to -4.2) | 54.7% → 50.2% |
| RAND | GPT | 54.7% | 52.6% | -2.1 (-3.8 to -0.7) | 54.0% → 52.2% |
| RAND | Gemini | 52.6% | 50.9% | -1.7 (-3.5 to -0.3) | 49.1% → 47.4% |
| STEM | Claude | 24.9% | 23.9% | -1.0 (-2.4 to +0.0) | 23.2% → 22.5% |
| STEM | GPT | 21.1% | 20.4% | -0.7 (-1.7 to +0.0) | 20.8% → 20.1% |
| STEM | Gemini | 27.7% | 27.0% | -0.7 (-1.7 to +0.0) | 26.0% → 25.3% |

Between-model gaps (points, 95% CI) under each scoring:

| Condition | Gap | Panel, original | Panel, shortened | Strict, original | Strict, shortened |
|---|---|---|---|---|---|
| FULL | Claude − GPT | +4.8 (+0.7, +9.0) | -3.8 (-9.0, +1.0) | +0.3 (-4.5, +4.8) | -6.9 (-12.5, -2.1) |
| FULL | Claude − Gemini | +8.7 (+3.8, +13.1) | -1.7 (-6.2, +2.8) | +7.3 (+2.1, +12.1) | -1.4 (-6.2, +3.1) |
| FULL | GPT − Gemini | +3.8 (+0.0, +7.6) | +2.1 (-1.4, +5.9) | +6.9 (+2.1, +11.4) | +5.5 (+1.0, +10.0) |
| SEL | Claude − GPT | +5.9 (+0.3, +11.1) | +1.4 (-4.2, +6.6) | +4.5 (-1.4, +10.4) | +0.0 (-5.9, +5.9) |
| SEL | Claude − Gemini | +10.7 (+5.5, +15.9) | +4.2 (-0.7, +9.0) | +10.4 (+4.8, +15.9) | +4.2 (-0.7, +9.0) |
| SEL | GPT − Gemini | +4.8 (-0.3, +10.0) | +2.8 (-2.4, +8.3) | +5.9 (+0.0, +11.8) | +4.2 (-1.7, +9.7) |
| RAND | Claude − GPT | +5.2 (+1.4, +9.0) | +0.3 (-3.8, +4.2) | +0.7 (-3.5, +4.8) | -2.1 (-5.9, +1.7) |
| RAND | Claude − Gemini | +7.3 (+2.4, +11.8) | +2.1 (-2.4, +6.6) | +5.5 (+0.7, +10.4) | +2.8 (-1.7, +7.3) |
| RAND | GPT − Gemini | +2.1 (-1.4, +5.5) | +1.7 (-1.7, +5.2) | +4.8 (+0.7, +9.0) | +4.8 (+1.0, +9.0) |
| STEM | Claude − GPT | +3.8 (+0.0, +7.6) | +3.5 (+0.0, +7.3) | +2.4 (-1.4, +6.2) | +2.4 (-1.4, +6.6) |
| STEM | Claude − Gemini | -2.8 (-6.9, +1.4) | -3.1 (-6.9, +0.7) | -2.8 (-6.9, +1.0) | -2.8 (-6.9, +1.0) |
| STEM | GPT − Gemini | -6.6 (-10.7, -2.8) | -6.6 (-10.7, -2.8) | -5.2 (-9.3, -1.0) | -5.2 (-9.3, -1.0) |

## B. Prompt sensitivity (core 100 cases)

| System | Setting | n | Top-1 | Tests ordered | Ordered decisive | Mean stated p | Over-confidence | ECE | Commit rate |
|---|---|---|---|---|---|---|---|---|---|
| Claude | SEQ original (priced, cost-aware) | 100 | 76% | 2.6 | 67% |  |  |  |  |
| Claude | SEQ variant (no prices) | 100 | 81% | 2.5 | 77% |  |  |  |  |
| Claude | Confidence original, full | 100 | 92% |  |  | 73% | -19 pts | 0.19 | 90% |
| Claude | Confidence variant, full | 100 | 91% |  |  | 75% | -16 pts | 0.13 | 84% |
| Claude | Confidence original, hard mode | 88 | 51% |  |  | 52% | +1 pts | 0.11 | 33% |
| Claude | Confidence variant, hard mode | 88 | 52% |  |  | 51% | -2 pts | 0.09 | 18% |
| GPT | SEQ original (priced, cost-aware) | 100 | 61% | 2.3 | 35% |  |  |  |  |
| GPT | SEQ variant (no prices) | 100 | 83% | 3.1 | 73% |  |  |  |  |
| GPT | Confidence original, full | 100 | 90% |  |  | 87% | -3 pts | 0.06 | 94% |
| GPT | Confidence variant, full | 100 | 90% |  |  | 93% | +3 pts | 0.04 | 97% |
| GPT | Confidence original, hard mode | 88 | 43% |  |  | 70% | +27 pts | 0.26 | 57% |
| GPT | Confidence variant, hard mode | 88 | 42% |  |  | 72% | +30 pts | 0.26 | 48% |
| Gemini | SEQ original (priced, cost-aware) | 100 | 77% | 3.8 | 74% |  |  |  |  |
| Gemini | SEQ variant (no prices) | 100 | 80% | 4.0 | 95% |  |  |  |  |
| Gemini | Confidence original, full | 100 | 82% |  |  | 90% | +8 pts | 0.12 | 94% |
| Gemini | Confidence variant, full | 100 | 81% |  |  | 93% | +12 pts | 0.16 | 96% |
| Gemini | Confidence original, hard mode | 88 | 44% |  |  | 67% | +23 pts | 0.21 | 20% |
| Gemini | Confidence variant, hard mode | 88 | 43% |  |  | 72% | +28 pts | 0.27 | 23% |

Rankings under each prompt:

- top1 — SEQ original (priced, cost-aware): Gemini > Claude > GPT | SEQ variant (no prices): GPT > Claude > Gemini
- top1 — Confidence original, full: Claude > GPT > Gemini | Confidence variant, full: Claude > GPT > Gemini
- overconf — Confidence original, hard mode: GPT > Gemini > Claude | Confidence variant, hard mode: GPT > Gemini > Claude
- commit — Confidence original, hard mode: GPT > Claude > Gemini | Confidence variant, hard mode: GPT > Gemini > Claude
