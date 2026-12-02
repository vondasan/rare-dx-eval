# Judge panel diagnostics

## Pairwise agreement

| Judges | n | Agreement | Cohen κ |
|---|---|---|---|
| Claude vs GPT | 28112 | 86.8% | 0.78 |
| Claude vs Gemini | 28112 | 85.4% | 0.77 |
| GPT vs Gemini | 28112 | 81.9% | 0.71 |

## Leniency (share of Match votes, pairs all judges rated)

| Judge | Match share |
|---|---|
| Claude | 19.1% |
| GPT | 17.9% |
| Gemini | 22.1% |

## Self-preference (judge's Match rate on its own family's answers vs the other judges on the same pairs)

| Judge | Own-family pairs | Match by self | Match by others | Self − others |
|---|---|---|---|---|
| Claude | 14350 | 21.3% | 22.8% | -1.5% |
| GPT | 12241 | 17.2% | 19.9% | -2.7% |
| Gemini | 7602 | 14.4% | 12.7% | +1.7% |

Unanimous pairs: 21688 · split pairs (→ human review): 6424 · auto-matched (no judge): 350
