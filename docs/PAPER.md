# One Test Away: LLM Diagnosis of Rare Diseases Depends on a Single Confirmatory Test

**Vedant Sandhu, Ava Homiar** · BMIF 202 (AIM 1) Final Project, Harvard University · December 2026
**Code and data:** [github.com/vondasan/rare-dx-eval](https://github.com/vondasan/rare-dx-eval) · PDF: `paper/main.pdf`
(workshop format, 5 pages excluding references and appendix). The earlier long version is `docs/PAPER_long.md`.

*Scores are preliminary: 23% of answers split the LLM grader panel and use the majority vote until a 200-answer human
sample is graded.*

---

**Abstract.** Large language models (LLMs) score highly on diagnostic benchmarks, but most of that evidence comes from
exam questions and common conditions. Rare-disease benchmarks are instead built from published case reports, which
raises two questions: do models reason through these cases or remember them, and what does their accuracy rest on? We
evaluated three general-purpose LLMs (GPT-5.4-mini, Gemini 3.5 Flash, Claude Sonnet 5.5) on 289 rare-disease case
reports from MedR-Bench under four evidence conditions, and probed memory, generalization to newer cases and
robustness. With the full case, first-choice accuracy was 79-87%, falling to 21-28% from the history alone. Models
recognized no source article, followed counterfactual edits to a new diagnosis in 88-95% of cases, and solved reports
published after their training as often as older ones when test results were shown. Yet removing the single decisive
finding cut accuracy by 27-35 points, and removing every confirmatory test left 41-46%, erasing the benefit of choosing
which tests to see. On 289 non-rare cases from the same source the drop was identical (31.8 points in both sets;
difference 0.0, 95% CI -7.2 to +7.2). Differences between models were small and reversed under alternative grading.
Case-report benchmarks therefore mainly measure whether a model can read the confirmatory test it is handed, for rare
and non-rare diseases alike.

## 1  Introduction

LLMs now match or exceed physicians on exam-style medical questions [1, 2] and curated diagnostic case series [3]. Most
of this evidence comes from multiple-choice questions and vignettes of common conditions, where the answer is usually
one of the most frequent diseases that fit the story. Rare diseases differ: each is uncommon, patients often wait years
for a diagnosis, and familiarity with common presentations helps less. Rare-disease benchmarks are built from published
case reports [4, 5], the kind of text models are trained on, so a high score could reflect recognition of a familiar
report rather than reasoning. Exposure is hard to test directly: membership tests on LLMs are near chance [6], and
reworded copies leave no exact trace [7].

We therefore built the evaluation in steps, each motivated by the last: (1) how accuracy depends on how much evidence
the model sees; (2) whether models show signs of memorizing source articles; (3) whether accuracy holds on reports
published after training; (4) whether answers ignore changes that should not matter and follow changes that should.
Perturbing cases revealed that most accuracy rested on one decisive finding, so (5) we asked whether this dependence is
specific to rare diseases by running the identical suite on non-rare cases from the same source.

**Contributions.** (i) A layered evaluation that separates evidence use, memory and robustness for rare-disease
diagnosis across three model families. (ii) A post-cutoff control matched in construction to the pre-cutoff set.
(iii) Evidence that accuracy hinges on a single confirmatory finding, quantified by a "hard mode". (iv) A same-source
non-rare control showing this dependence is not specific to rare disease. (v) A sensitivity analysis showing that model
rankings, unlike these shared effects, are fragile.

## 2  Related Work

**Benchmarks.** Multiple-choice medical QA is near saturation, and open-ended versions of the same diagnoses roughly
halve accuracy [8]. MedR-Bench [5] and RareBench [4] evaluate rare-disease diagnosis from case reports; on structured
profiles, LLMs still trail a dedicated rare-disease tool [9]. **Contamination.** Temporal splits are the accepted design
[10, 11], but only if pre- and post-cutoff sets are built the same way; hidden-word probes need a control for
predictable wording [12]. **Robustness and interaction.** Clinically irrelevant edits and distractors change medical
answers [13, 14]; such effects should be compared with run-to-run variation [15]. Accuracy falls when models must gather
evidence themselves [16-19]. **Confidence and grading.** Verbalized confidence tends to be overconfident [20].
Multi-family judge panels reduce single-judge bias [21], which matters because LLM judges favor their own outputs [22].

## 3  Methods

![Figure 1](figures/fig1_pipeline.png)

**Figure 1.** Study pipeline. Three case sets pass the same screen and an identical evaluation suite for all three
models, followed by three-tier grading and case-level statistics. Dashed: pending (human review) or descriptive.

**Case sets (Fig. 1).** MedR-Bench contains 957 diagnosis cases restructured by GPT-4o from case reports published
July-November 2024; 491 match Orphanet. We excluded vague diagnoses, multi-patient reports, cases with fewer than four
findings, and histories that give the answer away, kept at most two cases per disease, and used 289 **rare** cases (a
100-case core run three times). Each case has a history, a list of 4-10 named tests with hidden results (median 5), and
the published diagnosis. The 466 cases *without* an Orphanet match passed the same screen (310 eligible), from which we
drew 289 **non-rare** cases matched on organ system where possible (neurology 34 vs 54). The sets were similar in
history length (median 62 vs 66 words) and list length (median 5). "Non-rare" means not Orphanet-listed: these are
still published, often unusual, presentations. For a **post-cutoff** control we structured 100 rare-disease case
reports published September-November 2026 (Europe PMC open access) with gpt-oss-120b, and re-structured 107 of our 2024
cases from their original articles with the same pipeline, so the two sets differ only in publication date. We assume,
without confirmation, that all models' training data precede September 2026.

**Evidence conditions.** Each model gave three ranked diagnoses under four conditions: **FULL** (all findings); **SEL**
(the model picks two tests from the list, then receives their results); **RAND** (two random tests, identical for
every model); and **HIST** (history only). The *selection gain* SEL − RAND isolates the value of the model's choice.

**Memory and perturbations.** Models were asked to name the source article and to restore a word unique to that report.
Perturbations of the full case were generated by gpt-oss-120b (an OpenAI open-weight model, not tested here):
reordering, number-preserving paraphrase (230/289 passed a check), and two distractors (should not change the answer);
40 counterfactuals editing one or two findings so a related disease becomes correct; removal of the single *decisive*
finding flagged by the same model as reviewer; and **hard mode**, removing every confirmatory finding (disease-defining
variant, diagnostic histology, specific antibody, pathognomonic image) and re-running FULL, SEL and RAND on cases with
≥ 3 findings left (261 rare, 246 non-rare). The non-rare set received the identical conditions, decisive-finding
removal and hard mode.

**Models, grading and statistics.** GPT-5.4-mini, Gemini 3.5 Flash and Claude Sonnet 5.5 were queried through Harvard's
API gateway with "medium" reasoning, no web search and a fresh conversation per prompt (about 28,500 conversations).
Each distinct (case, answer) pair was graded once: exact synonym matches automatically (350), the remaining 28,112 by a
blinded panel of all three models (Match / Partial / Miss; Partial counts as wrong). Graders agreed well (Cohen's κ
0.71-0.78) with little self-preference (-2.7 to +1.7 points); the 23% of split answers use the majority vote pending a
200-answer human sample. The unit of inference is the case: paired case bootstrap (2,000 resamples) for within-case
contrasts, unpaired bootstrap between case sets, Holm correction within families. For rare vs non-rare, the statistic
is the difference between within-case drops (DiD). Sensitivity checks used a strict rule (correct only if both
*other*-family graders agree), organ-system reweighting, and rule-based shortening of answers to their core diagnosis.

## 4  Results

![Figure 2](figures/fig2_accuracy_by_condition.png)

**Figure 2.** First-choice accuracy (95% Wilson CI) by evidence condition. Solid: rare; light: non-rare (289 cases each).

**Accuracy falls as evidence is withheld; models choose better than chance.** With the full case, first-choice accuracy
on rare cases was 82%, 79% and 87% for GPT, Gemini and Claude (top-3: 85-92%), falling to 61-72% (SEL), 53-60% (RAND)
and 21-28% (HIST; Fig. 2). Choosing two tests beat two random tests by +11.4 (95% CI 5.2-17.3), +8.7 (2.8-14.9) and
+12.1 points (6.2-18.3; all p_Holm ≤ 0.007); the chosen pair contained the decisive finding 61-67% of the time vs 41% by
chance.

**No sign of memorized articles; memory helps only when evidence is thin.** No model named any source article (0/289).
Unique words were restored in 30-33% of cases, but at the same rate for post-cutoff reports the models cannot have seen
(42-43% vs 40-42%), so this probe measures predictable wording, not exposure. Post-cutoff cases were solved as often as
matched 2024 cases with findings, but 13-16 points less often from the history alone (Table 1), consistent with partial
recognition of published presentations.

**Table 1.** First-choice accuracy (%), post-cutoff (Sep-Nov 2026, n = 100) vs pipeline-matched pre-cutoff (2024, n = 107).

| Condition | GPT | Gemini | Claude |
|---|---|---|---|
| FULL | 79 vs 79 | 78 vs 77 | 83 vs 85 |
| SEL | 68 vs 72 | 71 vs 69 | 77 vs 74 |
| RAND | 51 vs 64 | 52 vs 60 | 58 vs 69 |
| HIST | **30 vs 46** (p = .021) | **30 vs 43** (p = .051) | **33 vs 46** (p = .049) |

![Figure 3](figures/fig4_perturbations.png)

**Figure 3.** (A) Change in full-case first-choice accuracy after each perturbation, paired with the unedited case (95%
CI); shaded: decisive-finding removal and hard mode. (B) Outcomes in 40 counterfactual cases.

**Robust to surface edits, responsive to evidence, dependent on one finding.** Reordering, paraphrase and distractors
changed accuracy by -4.8 to +0.3 points, none significant after correction; correctness flipped in 3.5-9.7% of cases,
comparable to two identical runs (0-7%), and the decoy condition was named in only 2-4% (Fig. 3A). In counterfactual
cases, models switched to the new correct diagnosis 88-95% of the time (Fig. 3B). Removing the single decisive finding,
however, cut accuracy by 34.9, 27.0 and 33.6 points (all p_Holm < 0.001). In hard mode, accuracy fell to 41%, 41% and
46%, barely above two random supporting findings (37-40%), and the selection gain vanished (+0.4 to +1.1, all p > 0.6;
Appendix Table A1).

![Figure 4](figures/fig5_decisive_rare_vs_nonrare.png)

**Figure 4.** Removing the decisive finding, rare vs non-rare. (A) Accuracy before (filled) and after (open) removal.
(B) Mean of three models with difference-in-differences (95% CI). (C) Drop by type of decisive test (95% CI).

**The dependence is the same for non-rare diseases.** Non-rare cases showed the same evidence ladder (Fig. 2) and a
similar selection gain (+10.4 to +12.5). Removing the decisive finding cost exactly as much: averaged over models,
accuracy fell from 82.7% to 50.9% (rare) and from 76.7% to 44.9% (non-rare), a drop of 31.8 points in both (DiD 0.0, 95%
CI -7.2 to +7.2; Fig. 4). Per-model differences (-5.2 to +4.2) were not significant, and results held under the strict
rule and organ-system reweighting. Hard mode also matched (pooled DiD +1.1, -6.4 to +9.1), with the selection gain
vanishing in both sets. The drop depended on the *type* of decisive test rather than rarity: about 40 points for biopsy
or pathology results in both sets, and roughly 17-26 for imaging, laboratory and other findings (Fig. 4C). Rare cases
were, if anything, easier (+6.0 points, 0.6-11.6), but only when the diagnosis was a single named disease (89.5% vs
78.1%); compound diagnoses scored alike (73.7% vs 74.4%; Appendix Table A3).

**Model differences are fragile.** Condition effects (15-60 points) were consistent across models, while between-model
gaps (≤ 10 points) were not. Claude led GPT by 4.8 points under the panel, but the lead vanished under the strict rule
(+0.3) and reversed when answers were shortened to their core diagnosis (-3.8), because Claude's answers were longer
(median 10 vs 4 and 2 words; Appendix Fig. A4). Two differences held under every check: GPT and Gemini overstated
confidence by 23-32 points when evidence was thin while Claude stayed within 3-12 (Appendix Fig. A3), and Gemini solved
5-7 points more cases from the history alone than GPT.

## 5  Discussion

**What case-report accuracy measures.** Three models from different developers reason from the evidence rather than
recite source reports, yet their accuracy rests on being handed one confirmatory test. Without it they converge on
41-46% and their ability to choose evidence no longer helps. Clinically this is sensible, since a genetic result or
biopsy often *is* the diagnosis, but it means case-report benchmarks test the final read-out of a work-up more than the
reasoning that leads to ordering the right test.

**Not specific to rare disease.** The identical drop in non-rare cases, with a CI excluding rare-specific effects larger
than about 7 points, indicates that the dependence comes from how case reports are written: a report is built around
the test that settled the case. What differs is *which* test settles it (genetic in 49 vs 18 cases). "Rare" also did
not mean "hard": many rare diseases are named syndromes with one telltale finding, whereas non-rare conditions reach
journals mainly when they present atypically, leaving more look-alikes. Rare-disease benchmarks from case reports may
therefore overstate how well models handle rarity itself.

**Recommendations.** Beside headline accuracy, diagnostic benchmarks should report accuracy with the confirmatory test
removed, a construction-matched post-cutoff comparison, a same-source control for the property of interest, calibration
when evidence is withheld, and the sensitivity of any model ranking to grading choices.

**Limitations.** Grading is provisional (23% panel splits; human review pending); LLM graders are not clinicians.
Perturbations, decisive and confirmatory labels and post-cutoff cases were produced by one OpenAI model, and MedR-Bench
itself by GPT-4o; we found no GPT advantage on these items. We tested one mid-tier model per developer with
non-equivalent "medium" reasoning settings. Training cutoffs are assumed. The study was designed and coded with an AI
coding assistant from one of the evaluated developers.

**Future work.** Without the decisive finding, models still solved about half of their previously correct cases. What
do they anchor on? In rare diseases, once a genetic result is removed, do they rely on the phenotype in the history,
supportive laboratory or imaging findings, or typical demographics; in non-rare conditions, on base rates?
Leave-one-finding-out ablations and comparisons of stated rationales with ablation effects could answer this.

**Conclusion.** LLM accuracy on rare-disease case reports is high and mostly genuine reasoning, but it largely reflects
reading the confirmatory test the report supplies, and this holds equally for non-rare diseases. Benchmarks should be
designed to test the diagnostic work-up, not only its final step.

## References

[1] K. Singhal et al. Large language models encode clinical knowledge. *Nature* 620:172-180, 2023.
[2] H. Nori et al. Can generalist foundation models outcompete special-purpose tuning? Case study in medicine. arXiv:2311.16452, 2023.
[3] D. McDuff et al. Towards accurate differential diagnosis with large language models. *Nature* 642:451-457, 2025.
[4] X. Chen et al. RareBench: can LLMs serve as rare diseases specialists? *KDD*, 2024.
[5] P. Qiu et al. Quantifying the reasoning abilities of LLMs on clinical cases (MedR-Bench). *Nat. Commun.* 16, 2025.
[6] M. Duan et al. Do membership inference attacks work on large language models? *COLM*, 2024.
[7] S. Yang et al. Rethinking benchmark and contamination for language models with rephrased samples. arXiv:2311.04850, 2023.
[8] Y. Zhu et al. DiagnosisArena: benchmarking diagnostic reasoning for large language models. arXiv:2505.14107, 2025.
[9] J. Reese et al. Systematic benchmarking demonstrates LLMs have not reached the diagnostic accuracy of traditional rare-disease decision support tools. *Eur. J. Hum. Genet.*, 2026. [check volume/pages]
[10] C. White et al. LiveBench: a challenging, contamination-limited LLM benchmark. *ICLR*, 2025.
[11] Wang et al. LiveClin: a live clinical benchmark without leakage. arXiv:2602.16747, 2026. [check authors]
[12] C. Deng et al. Investigating data contamination in modern benchmarks for large language models. *NAACL*, 2024.
[13] R. O. Ness et al. MedFuzz: exploring the robustness of large language models in medical question answering. arXiv:2406.06573, 2024.
[14] K. Vishwanath et al. Medical large language models are easily distracted. arXiv:2504.01201, 2025.
[15] Yang et al. Compared to what? Baselines and metrics for counterfactual prompting. *COLM*, 2026. [check authors]
[16] H. Nori et al. Sequential diagnosis with language models. arXiv:2506.22405, 2025.
[17] S. Schmidgall et al. AgentClinic: a multimodal agent benchmark to evaluate AI in simulated clinical environments. arXiv:2405.07960, 2024.
[18] S. S. Li et al. MediQ: question-asking LLMs and a benchmark for reliable interactive clinical reasoning. *NeurIPS*, 2024.
[19] S. Johri et al. An evaluation framework for clinical use of large language models in patient interaction tasks. *Nat. Med.* 31:77-86, 2025.
[20] T. Savage et al. Large language model uncertainty proxies: discrimination and calibration for medical diagnosis and treatment. *JAMIA* 32:139-149, 2025.
[21] P. Verga et al. Replacing judges with juries: evaluating LLM generations with a panel of diverse models. arXiv:2404.18796, 2024.
[22] A. Panickssery, S. R. Bowman, S. Feng. LLM evaluators recognize and favor their own generations. *NeurIPS*, 2024.

## Appendix

**Table A1.** First-choice accuracy on the 261 rare hard-mode cases.

| Evidence | GPT | Gemini | Claude |
|---|---|---|---|
| History only | 21% | 27% | 25% |
| Two random supporting findings | 38% | 37% | 40% |
| Two chosen supporting findings | 39% | 37% | 41% |
| All supporting findings | 41% | 41% | 46% |
| Original case (with confirmatory findings) | 83% | 79% | 87% |

**Table A2.** Change in first-choice accuracy (points); DiD = rare drop − non-rare drop (95% CI, unpaired bootstrap).

| Edit | Model | Rare | Non-rare | DiD |
|---|---|---|---|---|
| Remove decisive finding | GPT | -34.9 | -29.8 | -5.2 (-14.2, +3.5) |
| | Gemini | -27.0 | -31.1 | +4.2 (-4.2, +12.5) |
| | Claude | -33.6 | -34.6 | +1.0 (-6.9, +9.3) |
| | Mean of 3 | -31.8 | -31.8 | +0.0 (-7.2, +7.2) |
| Hard mode (full list) | GPT | -41.4 | -38.6 | -2.8 (-11.9, +6.9) |
| | Gemini | -37.9 | -39.0 | +1.1 (-7.9, +10.5) |
| | Claude | -41.0 | -45.9 | +4.9 (-3.7, +14.3) |
| | Mean of 3 | -40.1 | -41.2 | +1.1 (-6.4, +9.1) |
| Remove decisive, strict rule | GPT | -34.9 | -30.1 | -4.8 (-13.1, +3.5) |
| | Gemini | -25.6 | -30.8 | +5.2 (-2.8, +13.5) |
| | Claude | -31.5 | -34.3 | +2.8 (-5.5, +11.4) |

**Table A3.** Why rare cases are easier: full-case accuracy (mean of three models) by case type.

| Case type | Rare | Non-rare | Difference (95% CI) |
|---|---|---|---|
| All cases | 82.7% (289) | 76.7% (289) | +6.0 (+0.6, +11.6) |
| Single named disease | 89.5% (165) | 78.1% (181) | +11.4 (+4.9, +18.3) |
| Compound diagnosis | 73.7% (124) | 74.4% (108) | -0.7 (-9.6, +8.0) |
| A finding names the disease | 90.2% (112) | 83.1% (83) | +7.0 (-0.6, +14.6) |
| No finding names the disease | 78.0% (177) | 74.1% (206) | +3.9 (-3.1, +11.2) |
| Wrong answers graded close | 84% of 150 | 70% of 202 | |

When models missed a non-rare case they missed further (70% vs 84% of wrong answers graded Partial). A finding named the
disease outright more often in rare cases (39% vs 29%), explaining at most about one point of the gap.

**Table A4.** Accuracy (%) by model, condition and case set: first choice (95% CI) / top three.

| Condition | Set | GPT | Gemini | Claude |
|---|---|---|---|---|
| FULL | Rare | 82 (78-87) / 89 | 79 (74-83) / 85 | 87 (83-91) / 92 |
| | Non-rare | 74 (69-80) / 87 | 73 (68-78) / 82 | 83 (78-87) / 90 |
| SEL | Rare | 66 (61-72) / 73 | 61 (56-67) / 70 | 72 (67-77) / 78 |
| | Non-rare | 62 (56-67) / 72 | 61 (55-66) / 70 | 66 (60-71) / 76 |
| RAND | Rare | 55 (49-61) / 62 | 53 (47-58) / 62 | 60 (54-65) / 68 |
| | Non-rare | 49 (44-55) / 61 | 49 (44-55) / 59 | 55 (49-61) / 64 |
| HIST | Rare | 21 (16-26) / 30 | 28 (23-33) / 33 | 25 (20-30) / 35 |
| | Non-rare | 18 (13-22) / 25 | 20 (16-25) / 26 | 21 (16-26) / 27 |

**Table A5.** Drop when the decisive finding is removed, by type of decisive test (mean of three models; points, 95% CI).

| Decisive test | Rare: n, drop | Non-rare: n, drop |
|---|---|---|
| Biopsy / pathology | 112, -40.2 (-48.8, -31.8) | 127, -42.0 (-50.4, -33.3) |
| Imaging | 47, -24.1 (-36.2, -12.8) | 61, -23.5 (-33.9, -14.2) |
| Genetic | 49, -37.4 (-49.0, -27.2) | 18, -46.3 (-68.5, -25.9) |
| Laboratory | 40, -25.8 (-37.5, -15.8) | 25, -17.3 (-26.7, -8.0) |
| Other | 41, -17.1 (-26.0, -8.9) | 58, -20.1 (-29.3, -11.5) |

![Figure A1](figures/fig3_contamination.png)

**Figure A1.** (A) Post-cutoff minus pre-cutoff accuracy by condition (95% CI). (B) Hidden-word restoration on
MedR-Bench, re-structured 2024 and post-cutoff cases: equal rates on unseen reports show the probe measures predictable
wording.

![Figure A2](figures/fig6_hard_mode.png)

**Figure A2.** Hard mode, rare vs non-rare: accuracy on original cases (outline) and after removing every confirmatory
finding (filled); lighter bars are non-rare (rare n = 261, non-rare n = 246).

![Figure A3](figures/fig7_confidence_pr_reliability.png)

**Figure A3.** Stated confidence (rare cases). (A) Precision-recall curves for detecting correct answers from stated
probability (AP); bars at the right edge mark base accuracy. (B) Reliability diagrams with 10-bin ECE.

With full evidence, AP was 0.96, 0.86 and 0.98 (GPT, Gemini, Claude), falling to 0.63-0.75 in hard mode and 0.46-0.58
from history alone. In hard mode GPT committed to a diagnosis in 54% of cases (Gemini 21%, Claude 27%). In a sequential
condition with priced tests, accuracy depended on ordering the decisive finding (79-82% when ordered, 41-59% when not);
removing prices and cost wording raised GPT's core accuracy from 61% to 83%.

![Figure A4](figures/fig8_model_gap_sensitivity.png)

**Figure A4.** Full-case gap between models (rare cases; 95% CI) under the judge panel, the strict rule, answers
shortened to the core diagnosis, and both.

**Table A6.** Agreement between LLM graders (28,112 answers). Self-preference: Claude -1.5, GPT -2.7, Gemini +1.7 points.

| Graders | Agreement | Cohen κ |
|---|---|---|
| Claude vs GPT | 86.8% | 0.78 |
| Claude vs Gemini | 85.4% | 0.77 |
| GPT vs Gemini | 81.9% | 0.71 |
