# Judge panel diagnostics

## Pairwise agreement

| Judges | n | Agreement | Cohen κ |
|---|---|---|---|
| Claude vs GPT | 2818 | 85.4% | 0.77 |
| Claude vs Gemini | 2818 | 84.2% | 0.76 |
| GPT vs Gemini | 2818 | 80.8% | 0.70 |

## Leniency (share of Match votes, pairs all judges rated)

| Judge | Match share |
|---|---|
| Claude | 22.6% |
| GPT | 21.0% |
| Gemini | 26.0% |

## Self-preference (judge's Match rate on its own family's answers vs the other judges on the same pairs)

| Judge | Own-family pairs | Match by self | Match by others | Self − others |
|---|---|---|---|---|
| Claude | 1416 | 24.2% | 25.4% | -1.1% |
| GPT | 1249 | 20.9% | 23.9% | -3.0% |
| Gemini | 802 | 17.0% | 15.2% | +1.7% |

Unanimous pairs: 2121 · split pairs (→ human review): 697 · auto-matched (no judge): 46
