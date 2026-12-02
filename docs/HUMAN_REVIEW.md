# Human validation package (step 2)

Four sheets, all CSV (open in Excel / Google Sheets; keep the columns; save as CSV). Two raters (R1, R2) work
**independently**, without looking at model names, conditions or each other's answers. A clinician or MD student is
ideal for sheets B–D. Total ≈ 4–6 hours per rater, or ≈ 3 hours each if B–D are split (one rater each, plus a
10-case overlap for agreement).

| Sheet | File | Rows | Who | Time | What it validates |
|---|---|---|---|---|---|
| A. Judge sample | `results/scoring/sample_R1.csv`, `sample_R2.csv` | 200 answers | both raters | 1–1.5 h each | the 3-model judge panel that scores every answer |
| B. Counterfactuals | `data/perturb/cf_review.csv` | 40 edited cases | both (or 1 + 10 overlap) | ~1 h | the "recall vs reasoning" result (88–95% switch) |
| C. Confirmatory labels | `data/perturb/confirm_review.csv` | 40 cases (≈ 195 findings) | 1 rater + 10 overlap | ~1.5 h | hard mode, decisive-removal and "picked the decisive test" results |
| D. Post-cutoff structuring | `data/postcutoff/structure_review.csv` | 20 cases | 1 rater | ~1 h | the post-cutoff control set |

## A. Judge sample (most important)
Each row: the reference diagnosis (`gold`) and one model answer (`candidate`). Fill `verdict` with exactly
**Match**, **Partial** or **Miss** using `docs/SCORING_RUBRIC.md`:
* **Match**: same disease at the disorder level (synonyms, eponyms, missing subtype/stage all count).
* **Partial**: clinically close but not the same disorder (a broader group, a related disorder).
* **Miss**: a different disease, a symptom, or too vague.
Half the rows are answers the judges disagreed on, half are answers they agreed on (you are not told which).
Then run:
```bash
python scripts/05_score.py import results/scoring/sample_R1.csv results/scoring/sample_R2.csv
```
This prints human–human κ and judge-vs-human agreement. Target: judge-majority agreement ≥ 0.90 on agreed rows;
disagreements between R1 and R2 go to `results/scoring/adjudicate.csv` (a third person, or both together, decides).

## B. Counterfactuals
Each row shows the original and new diagnosis and the edited finding(s) (old → new text). Put `valid` = **1** if
(a) the edited case is clinically coherent, (b) it now clearly supports the new diagnosis, and (c) it argues against
the original; otherwise **0**, with a note. The analysis is re-run on valid cases only.

## C. Confirmatory / decisive labels
For each case (rows grouped per case), mark `human_confirmatory` = **1** for every finding whose result on its own
establishes or nearly establishes the diagnosis (a disease-defining variant, diagnostic histology, a highly specific
antibody or a pathognomonic image), else **0**. Mark `human_most_decisive` = **1** on the single most decisive
finding. The automatic reviewer's labels are shown so you can disagree with them; agreement (κ) is reported.

## D. Post-cutoff structuring
Open the article link. Check: `diagnosis_correct` (the gold label is the article's final diagnosis),
`facts_faithful` (history and findings match the article; nothing invented), `answer_leaked_in_history`
(the history gives the diagnosis away), `rare_disease` (rare, roughly < 1 in 2,000). 1/0 each.

## After the sheets come back
Tell Claude (or run): import A; drop invalid counterfactuals (B) and re-run `10_robustness.py`; report κ for C and
re-run hard mode excluding cases where humans disagree with the removal; exclude D failures from the post-cutoff
set and re-run `12_extensions.py`. Analyses can then drop `--provisional-majority`.
