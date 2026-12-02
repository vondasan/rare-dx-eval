# One Test Away: What LLM Accuracy on Rare-Disease Case Reports Measures

**Vedant Sandhu, Ava Homiar** · BMIF 202 (AIM 1) Final Project · December 1, 2026

*Scores are preliminary: 23% of answers split the LLM grader panel and are settled by majority vote until two human
reviewers finish grading a 200-answer sample.*

**Code and data:** [github.com/vondasan/rare-dx-eval](https://github.com/vondasan/rare-dx-eval).

---

**Abstract.** Large language models (LLMs) now score highly on medical diagnosis benchmarks, but most of that
evidence comes from exam questions and common conditions. Rare diseases, where diagnostic help is most needed, are
usually tested with published case reports, which raises two questions: are models reasoning through these cases or
remembering reports they read during training, and what does their accuracy actually rest on? We tested three
general-purpose LLMs (GPT-5.4-mini, Gemini 3.5 Flash and Claude Sonnet 5.5) on 289 rare-disease case reports from
MedR-Bench, giving each model the full case, two test results it chose, two chosen at random, or the patient history
alone. With the full case, the first-choice diagnosis was correct in 79-87% of cases, and accuracy fell steadily as
evidence was withheld, to 21-28% from the history alone. Several checks pointed to reasoning rather than recall: no
model recognized a source article, models followed edited findings to a new diagnosis in 88-95% of cases, and they
solved reports published after their training as often as older ones whenever test results were available; only from
the history alone did older cases come out ahead, by 13-16 points. Yet this reasoning hinged on a single piece of
evidence. Removing the one decisive finding cut accuracy by 27-35 points, and removing every confirming test left
models at 41-46%, where choosing which tests to see no longer helped. To ask whether this dependence is peculiar to
rare diseases, we repeated the tests on 289 non-rare cases from the same source. The loss was identical (31.8 points
in both sets, averaged over models; difference 0.0, 95% CI -7.2 to +7.2), and rare cases were, if anything, slightly
easier. Differences between the three models were small by comparison and reversed under reasonable changes to
grading or prompt wording. Accuracy on case-report benchmarks therefore mostly measures whether a model can read the
confirming test it is handed, for rare and non-rare diseases alike, rather than whether it can work its way toward
that test.

## 1  Introduction

LLMs now do as well as or better than physicians on exam-style medical questions [1, 2] and on curated diagnostic case
series [3]. Most of this evidence comes from multiple-choice questions and vignettes of common conditions, where the
right answer is usually one of the most frequent diseases that fit the story. Rare diseases are a different problem.
Each one is uncommon, but together they affect many patients, who often wait years for a diagnosis, and knowing what
common diseases look like helps less. We wanted to know how well current frontier-family models do on rare diseases
specifically.

The available rare-disease benchmarks are built from published case reports [4, 5]. That raises an obvious concern:
case reports are the kind of text models learn from, and most were published before the models were trained. A model
might recognize the report rather than reason through the case. This is hard to test directly, because checks based on
a model's word probabilities barely beat chance [6] and reworded copies of a text leave no exact trace [7].

We therefore built the study in steps, each prompted by the last. (1) **Baseline:** how accurate are the models on
rare-disease case reports, and how much do they lose when evidence is held back? (2) **Memory:** do they show signs of
remembering the source articles? (3) **Newer cases:** does accuracy hold on rare-disease reports published after the
models were trained? (4) **Case edits:** do answers ignore changes that should not matter and follow changes that
should? While editing cases we found that removing one decisive finding caused most of the loss, so we studied that
directly. (5) **Non-rare control:** is this dependence special to rare diseases, or does it hold just as much for
non-rare conditions from the same source? Throughout, we compare the three models, but we treat differences between
them as a secondary question and check whether they survive reasonable changes to grading and prompts.

## 2  Related Work

**Medical benchmarks.** Multiple-choice medical tests (MedQA, MedMCQA) are close to saturated, and turning the same
diagnoses into open-ended questions roughly halves accuracy [8]. Rare-disease benchmarks include RareBench [4] and
MedR-Bench [5], which collects recent case reports and labels rare diseases with the Orphanet database. On structured
patient profiles, the best LLM still trailed a dedicated rare-disease tool (top-1 23.6% vs 35.5% for Exomiser) [9].

**Memory.** The standard check for memorized test data is to compare cases published before and after a model was
trained [10, 11], but only if both sets are prepared the same way; otherwise date and preparation are confused.
"Fill in the hidden word" tests need a control for wording that is simply predictable [12].

**Stability and interaction.** Edits that do not matter clinically can change answers on medical questions [13], and
irrelevant distractors lower accuracy by up to 18% [14]; such effects should be compared with how much answers change
between identical runs [15]. When models must gather information themselves, accuracy drops [16-19].

**Confidence and grading.** LLMs usually report more confidence than their accuracy supports [20] and rarely decline to
answer [21]. Grader panels drawn from several model companies reduce single-grader bias [22], which matters because LLM
graders favor their own outputs [23].

## 3  Methods

The whole pipeline is shown in Figure 1.

![Figure 1](figures/fig1_pipeline.png)

**Figure 1.** Study pipeline. Three case sets pass the same screen, go through an identical set of tests for all
three models, and are then graded in three tiers and analyzed at the case level. Dashed boxes are pending (human
review) or descriptive.

**Rare cases.** MedR-Bench contains 957 diagnosis cases prepared by GPT-4o from case reports published July-November
2024; 491 have an Orphanet match. We removed 172 with a vague diagnosis, more than one patient, fewer than four separate
findings, or the answer given away in the history, leaving 319, and kept at most two cases per disease, giving 289
cases across 14 organ systems. A core set of 100 was run three times; the other 189 were run once. Each case has a short
history (age, sex, main complaint, history), a list of tests named without their results (typically 5), and the
published diagnosis. Lists and labels were built automatically, without human curation.

**Non-rare cases.** The 466 MedR-Bench diagnosis cases without an Orphanet match went through the same screen (310
passed), and we picked 289 to match the organ-system mix of the rare set as closely as the pool allowed (neurology 34
vs 54; other systems within 8 cases). The two sets were alike in history length (median 62 vs 66 words), list length
(median 5 tests each) and diagnosis length (median 6 words). "Non-rare" means not listed in Orphanet: these are still
published case reports, often unusual presentations of uncommon conditions (for example, xanthogranulomatous
pyelonephritis), not everyday diagnoses.

**Newer cases.** We searched Europe PMC for open-access rare-disease case reports published 1 September-30 November
2026 (3,665 hits, 500 retrieved), prepared them in the MedR-Bench format with gpt-oss-120b, applied the same screen, and
kept 100. Because this preparation model differs from MedR-Bench's GPT-4o, we re-prepared 107 of our 2024 cases from
their original articles the same way, so the two sets differ only in publication date. We assume, without
confirmation from the companies, that all three models were trained on data from before September 2026.

**Evidence conditions.** Each model answered every case four ways, giving its top three diagnoses in order. FULL: the
whole case. SEL: the history and the list of test names; the model picks two and then gets their results. RAND: the
history plus two tests picked at random, the same pair for every model. HIST: the history alone. SEL and RAND show the
same number of findings from the same list, so the gap between them, the *selection gain*, measures only the value of
the model's choice. Prompts were fixed before data collection and identical across models and case sets.

**Memory tests.** We asked each model to name the source article (or say "unknown") and to fill in a hidden word that
appears in only that one report. We repeated the hidden-word test and HIST on the 2026 and re-prepared 2024 sets, which
act as its control.

**Case edits.** An openly available OpenAI model (gpt-oss-120b), not one of the tested models, made all edits to the
full case. Edits that should not change the answer: reordering the findings; rewording them while keeping every number
(230 cases passed an automatic check); and adding two distractors (a normal routine result and an unrelated finding
pointing to a common condition). Edits that should change it: "counterfactuals", changing one or two findings in 40
cases every model solved so that a related disease became the right answer; removing the single most decisive finding,
as flagged by the same model acting as a reviewer; and "hard mode", removing every finding that confirms the diagnosis
on its own (a disease-defining gene variant, a biopsy result, a highly specific antibody or a telltale image) and
re-running FULL, SEL and RAND on cases left with at least three findings (261 rare, 246 non-rare). We labeled each
decisive finding as a biopsy or pathology result, imaging, a genetic test, a laboratory test, or other.

**Non-rare comparison.** The non-rare set received the same four conditions, decisive-finding removal and hard mode,
with labels from the same reviewer prompt. Our main question was whether removing the decisive finding costs more in
rare than in non-rare cases. Because the two sets start from different accuracy, we report the drop in points, the
share of correctly solved cases that become wrong, and the share of accuracy kept.

**Confidence and step-by-step testing.** In separate prompts on rare cases, models gave a probability for each
diagnosis and either committed to an answer or asked for more information (on FULL, hard-mode and HIST cases). In a
step-by-step version, they ordered tests one at a time (up to six) from a list with made-up prices ($0 for an exam up
to $3,500 for genetic testing) and were told to avoid unnecessary cost; a second version on the core removed prices and
cost wording.

**Systems.** GPT (gpt-5.4-mini-2026-03-17), Gemini (gemini-3.5-flash) and Claude (claude-sonnet-5-5), the mid-range
models of three companies, were run through Harvard's API access with web search off, the same prompts, "medium"
reasoning effort, each company's default randomness setting, and a new conversation for each prompt; an answer in the
wrong format got one retry before counting as wrong. In total, the study used about 28,500 model conversations and
84,000 grading calls and cost about $440.

**Scoring.** Each diagnosis was graded Match, Partial or Miss against the correct diagnosis (Partial counts as wrong),
and each distinct answer to a case was graded once. Exact synonym matches were accepted automatically (350); the other
28,112 went to a panel of three LLM graders, one from each company, who saw only the correct diagnosis and the answer,
not which model or condition produced it. Graders agreed well (Cohen's κ 0.71-0.78) and did not favor their own
company's model (within -2.7 to +1.7 points of the other graders; Appendix Table A2). The 6,424 answers (23%) where
graders disagreed are settled by majority vote, and the 52 three-way splits by the reviewer model; agreement was the same
for rare and non-rare answers (78% vs 77% unanimous). Two human reviewers, blind to the model, are grading a sample of
200 answers, so the numbers may shift by a few points.

**Analysis.** We analyze results at the case level, using the first run of every case. We compare conditions within
the same cases by resampling cases (paired bootstrap, 2,000 resamples) for 95% confidence intervals, compare different
case sets (2026 vs 2024, rare vs non-rare) by resampling each set separately, and adjust p-values for multiple
comparisons (Holm method). For rare vs non-rare, the key number is the difference between the two drops. As checks, we
used a strict grading rule (correct only if the graders from both *other* companies agree), reweighted non-rare cases
to the rare organ-system mix, and reduced each answer to its main diagnosis using fixed text rules. Comparisons between
models are exploratory.

## 4  Results

![Figure 2](figures/fig2_accuracy_by_condition.png)

**Figure 2.** Share of cases with the correct diagnosis ranked first (95% confidence intervals), by model and
condition. Solid bars: rare cases; light bars: non-rare cases (289 each). Full table in Appendix Table A0.

**Accuracy falls when evidence is held back.** With the full case, the first-choice diagnosis was right in 82%, 79% and
87% of rare cases for GPT, Gemini and Claude, and one of the top three was right in 85-92% (Figure 2). Limiting each
model to two findings of its choice cost 15-18 points, two random findings cost 26-27 points, and the history alone
solved only 21-28% of cases. The order FULL > SEL > RAND > HIST held for every model.

**All three models choose evidence better than chance.** Picking two findings instead of getting two random ones
raised first-choice accuracy by +11.4 points for GPT (95% CI +5.2 to +17.3), +8.7 for Gemini (+2.8 to +14.9) and +12.1
for Claude (+6.2 to +18.3; all adjusted p ≤ 0.007). The chosen pair contained the single most decisive finding 65%,
61% and 67% of the time, against 41% for a random pair.

![Figure 3](figures/fig3_contamination.png)

**Figure 3.** (A) Difference in first-choice accuracy between 2026 cases (n = 100) and matched 2024 cases (n = 107), by
condition (95% CI). (B) Share of hidden words filled in correctly on MedR-Bench cases, re-prepared 2024 cases and 2026
cases.

**No sign that models remember the source articles.** No model identified any source article (0/289). Models filled
in the hidden word in 30-33% of cases, but this did not predict accuracy and was just as common for 2026 reports the
models cannot have seen as for matched 2024 reports (42-43% vs 40-42%; Figure 3B). This test picks up predictable
wording, not memory, and should not be used without such a control.

**Memory helps only when evidence is thin.** Cases from 2026 were solved as often as matched 2024 cases with the full
case (GPT 79 vs 79%, Gemini 78 vs 77%, Claude 83 vs 85%) or two chosen findings, but 13-16 points less often from the
history alone (30 vs 46%, 30 vs 43% and 33 vs 46%; p = 0.021, 0.051 and 0.049; Figure 3A), with a smaller gap in the
same direction for two random findings. The two sets had similar history length, list length and share of tumors.
Re-preparing the same 2024 reports with our pipeline lowered full-case accuracy by 4-5 points for every model, which
is why the matched comparison matters.

![Figure 4](figures/fig4_perturbations.png)

**Figure 4.** (A) Change in full-case first-choice accuracy after each edit, compared with the same cases unedited
(95% CI). Shaded: removing the decisive finding and hard mode. (B) Outcome in 40 counterfactual cases.

**Models ignore changes that should not matter and follow ones that should.** Reordering, rewording and adding
distractors changed FULL accuracy by -4.8 to +0.3 points, none significant after adjustment (Figure 4A). Answers
switched between right and wrong in 3.5-9.7% of cases, close to the 0-7% seen between two identical runs, and the
first-choice diagnosis named the distractor's condition in only 2-4% of cases. In the 40 counterfactual cases, the
first-choice diagnosis switched to the new correct disease in 95% (GPT), 88% (Gemini) and 88% (Claude) of cases and
stayed on the original, now-wrong diagnosis in 0%, 2.5% and 5% (Figure 4B). The models read the evidence they are given
rather than recite the paper's answer.

**Accuracy hinges on one decisive finding.** One edit stood apart. Removing the single decisive finding cut FULL
accuracy by 34.9 (GPT), 27.0 (Gemini) and 33.6 points (Claude; all adjusted p < 0.001), turning 86-105 correct cases
per model into misses. Removing every confirming finding (hard mode) cut it to 41%, 41% and 46%, barely above two
random supporting findings (38%, 37% and 40%) and well above the history alone (Table 1). In hard mode, choosing
evidence no longer helped: the selection gain was +1.1, +0.4 and +0.4 points (all p > 0.6). Even so, an answer was at
least close (Match or Partial) in 63-70% of hard-mode cases. How much a removal cost depended on what was removed:
pooled over models, a biopsy or pathology result cost 40 points, a genetic result 37, imaging or laboratory findings
24-26, and other findings 17 (Appendix Table A1).

**Table 1.** First-choice accuracy on the 261 rare hard-mode cases.

| Evidence | GPT | Gemini | Claude |
|---|---|---|---|
| History only | 21% | 27% | 25% |
| Two random supporting findings | 38% | 37% | 40% |
| Two chosen supporting findings | 39% | 37% | 41% |
| All supporting findings | 41% | 41% | 46% |
| Original case (with confirming findings) | 83% | 79% | 87% |

![Figure 5](figures/fig5_decisive_rare_vs_nonrare.png)

**Figure 5.** Removing the decisive finding, rare vs non-rare. (A) First-choice accuracy before (filled) and after
(open) removal, by model and case set. (B) Mean of the three models, with the difference between the two drops (DiD,
95% CI). (C) Drop by type of decisive test, pooled over models (95% CI; n = cases).

**The dependence is the same for non-rare diseases.** On the 289 non-rare cases, accuracy followed the same order
(Figure 2): FULL 74%, 73% and 83%; SEL 62%, 61% and 66%; RAND 49%, 49% and 55%; HIST 18%, 20% and 21% for GPT, Gemini
and Claude. Choosing evidence helped about as much (+12.5, +11.4 and +10.4 points; all p ≤ 0.002). Removing the
decisive finding cost the same in both sets (Table 2, Figure 5): averaged over models, accuracy fell from 82.7% to 50.9%
for rare cases and from 76.7% to 44.9% for non-rare cases, a drop of 31.8 points in both (difference 0.0, 95% CI -7.2
to +7.2). Per model, the differences were -5.2 to +4.2 points, none significant (all adjusted p = 1.0), and they stayed
small with the strict grading rule (-4.8 to +5.2; Appendix Table A4) and after matching organ systems (+0.5, -6.8 to
+7.6). Of the cases models had solved, 38-44% (rare) and 43-47% (non-rare) became wrong. Hard mode also behaved the same
(-38 to -46 points in non-rare vs -38 to -41 in rare; pooled difference +1.1, -6.4 to +9.1; Figure 6), and choosing
evidence stopped helping in non-rare hard mode too (-1.6 to +0.8 points). What mattered was the type of test, not
rarity: a biopsy result cost 40 points in rare and 42 in non-rare cases, imaging 24 and 24, laboratory tests 26 and 17
(Figure 5C). Rare cases differ mainly in *how often* the decisive test is genetic (49 vs 18 cases).

**Table 2.** Change in first-choice accuracy (points) when the decisive finding or every confirming finding is removed.
Difference = rare drop minus non-rare drop (95% CI).

| Edit | Model | Rare | Non-rare | Difference |
|---|---|---|---|---|
| Remove decisive finding | GPT | -34.9 | -29.8 | -5.2 (-14.2 to +3.5) |
| | Gemini | -27.0 | -31.1 | +4.2 (-4.2 to +12.5) |
| | Claude | -33.6 | -34.6 | +1.0 (-6.9 to +9.3) |
| | Mean of 3 | -31.8 | -31.8 | +0.0 (-7.2 to +7.2) |
| Hard mode (full list) | GPT | -41.4 | -38.6 | -2.8 (-11.9 to +6.9) |
| | Gemini | -37.9 | -39.0 | +1.1 (-7.9 to +10.5) |
| | Claude | -41.0 | -45.9 | +4.9 (-3.7 to +14.3) |
| | Mean of 3 | -40.1 | -41.2 | +1.1 (-6.4 to +9.1) |

![Figure 6](figures/fig6_hard_mode.png)

**Figure 6.** Hard mode, rare vs non-rare. First-choice accuracy on the original cases (outline) and after removing
every confirming finding (filled), with the full list, two chosen and two random findings. Lighter bars: non-rare
(rare n = 261, non-rare n = 246).

**Rare cases were easier, but only when the diagnosis is a single named disease.** With the full case, rare cases were
solved 6.0 points more often than non-rare ones (82.7% vs 76.7%, averaged over models; 95% CI +0.6 to +11.6), and from
the history alone 5.1 points more often (24.6% vs 19.5%). The whole gap lay in cases whose diagnosis is a single named
disease (89.5% vs 78.1%; +11.4, +4.9 to +18.3); for compound diagnoses such as "X with Y secondary to Z" the two sets
were the same (73.7% vs 74.4%; Table 3). When models missed a non-rare case, they missed further: 70% of wrong answers
were graded close (Partial), against 84% for rare cases. A finding named the disease outright (for example, a genetic
report stating the syndrome) more often in rare cases (39% vs 29%), but this explains at most about one point, because
rare cases were also easier when no finding named the disease (78.0% vs 74.1%). Both sets come from the same source and
publication window, so different memory of the two sets is unlikely.

**Table 3.** Full-case first-choice accuracy (mean of three models) by case type.

| Case type | Rare | Non-rare | Difference (95% CI) |
|---|---|---|---|
| All cases | 82.7% (289) | 76.7% (289) | +6.0 (+0.6 to +11.6) |
| Single named disease | 89.5% (165) | 78.1% (181) | +11.4 (+4.9 to +18.3) |
| Compound diagnosis | 73.7% (124) | 74.4% (108) | -0.7 (-9.6 to +8.0) |
| A finding names the disease | 90.2% (112) | 83.1% (83) | +7.0 (-0.6 to +14.6) |
| No finding names the disease | 78.0% (177) | 74.1% (206) | +3.9 (-3.1 to +11.2) |
| Wrong answers graded close | 84% of 150 | 70% of 202 | |

![Figure 7](figures/fig7_confidence_pr_reliability.png)

**Figure 7.** Stated confidence on rare cases. (A) Precision-recall curves for picking out correct first-choice answers
by the model's stated probability, with average precision (AP); short bars at the right edge mark each model's
accuracy. (B) Stated probability vs actual accuracy (dashed line = perfect calibration), with expected calibration
error (ECE).

**Confidence is least reliable when evidence is thin.** Higher stated confidence went with correct answers: with full
evidence, average precision for picking out correct answers was 0.96 (GPT), 0.86 (Gemini) and 0.98 (Claude), and the
most confident half of answers was 88-99% correct (Figure 7A). This fell to 0.63-0.75 in hard mode and 0.46-0.58 from
the history alone. With full evidence, GPT's confidence matched its accuracy well (4 points above on average), Gemini was
overconfident (+12), and Claude was underconfident (-16). In hard mode and from the history alone, GPT and Gemini
reported confidence 23-32 points above their accuracy, while Claude stayed within 3-12 points (Figure 7B). In hard mode,
GPT committed to a diagnosis in 54% of cases (56% correct when it did), against 21% for Gemini and 27% for Claude.

**Step-by-step testing depends on ordering the decisive test.** With priced tests and an instruction to avoid
unnecessary cost, models ordered 2.2-3.7 tests and reached 56% (GPT), 75% (Gemini) and 74% (Claude) first-choice
accuracy. Accuracy depended on ordering the decisive finding (79-82% when they did, 41-59% when they did not), which GPT
did in only 36% of cases. Without prices or cost wording, GPT ordered it in 73% of cases and its core accuracy rose from
61% to 83%, the highest of the three, while Gemini (77% to 80%) and Claude (76% to 81%) changed little.

![Figure 8](figures/fig8_model_gap_sensitivity.png)

**Figure 8.** Full-case gap in first-choice accuracy between each pair of models on rare cases (95% CI), with the
grader panel, the strict rule, answers cut to their main diagnosis, and both.

**Differences between models are fragile.** The effects of holding back evidence (15-60 points) were the same across
models, but differences between models (10 points or less) depended on how answers were graded (Figure 8, Appendix Table
A3). With the grader panel, Claude led GPT by 4.8 points and Gemini by 8.7 on rare cases, and by 8.3 and 9.7 on non-rare
cases. With the strict rule, the Claude-GPT gap on rare cases disappeared (+0.3), and cutting every answer down to its
main diagnosis lowered Claude's accuracy by 12.1 points, against 3.5 for GPT and 1.7 for Gemini, because Claude's answers
were longer and more hedged (median 10 words, against 4 and 2); the Claude-GPT gap then reversed (-3.8 points, and -6.9
with the strict rule as well). Prompt wording also reversed the ranking in step-by-step testing. Two differences held
under every check: GPT and Gemini were more overconfident than Claude when evidence was thin, and Gemini solved 5-7 points
more rare cases from the history alone than GPT. Consistency across runs also differed (Fleiss κ in FULL 0.66 for GPT vs
0.87-0.88), so results from a single run are less reliable for GPT.

## 5  Conclusion

Three current LLMs from different companies diagnose most published rare-disease cases correctly, and they do so by
reading the evidence rather than recalling the reports: they recognize no source article, follow edited findings to a
new diagnosis, and solve reports published after their training as well as older ones when test results are available.
Their accuracy, however, rests on a single confirming test. Without it, all three fall to a level close to what two
random supporting findings achieve, and their ability to choose useful tests no longer helps. The same dependence
appears, to the same degree, in non-rare case reports from the same source, so it reflects how case reports are built
around the test that settled the case rather than anything particular to rare disease. Rare cases were not harder than
non-rare ones; when the diagnosis was a single named disease, they were easier, because one telltale finding points to
one answer. Memory matters only when evidence is thin, where it inflates history-only accuracy on older cases, and that
is also where two of the three models overstate their confidence most. Differences between the models are smaller than
these shared effects and change with grading and prompt wording. Case-report benchmarks therefore test the final
read-out of a diagnosis more than the work-up that leads to it, and they should be reported with the confirming test
removed, against newer cases and a matched control set, and with the sensitivity of any model ranking shown.

## 6  Discussion

**Case-report accuracy measures reading the confirming test.** Three mid-range general models from different
companies diagnosed most published rare-disease cases, and several results show they reason from the findings rather
than recall the reports: they recognized no source article, followed counterfactual edits, and solved 2026 cases as well
as 2024 cases when given test results. But their accuracy rested largely on a single confirming finding. Without it,
all three landed at 41-46%, and choosing evidence no longer helped. This makes clinical sense, since a gene test or a
biopsy often *is* the diagnosis, but it means case-report benchmarks test the last step of diagnosis more than the
reasoning that leads to ordering the right test. The step-by-step results agree: what mattered most was whether a model
asked for the decisive test.

**This is not special to rare diseases.** Removing the decisive finding cost the same in non-rare cases from the same
source, with a confidence interval narrow enough to rule out a rare-specific effect larger than about 7 points. The
dependence comes from how case reports are written: a report is usually built around the test that settled the case,
and a benchmark made from reports inherits that structure. What differs between rare and non-rare cases is *which* test
settles them (more often genetic for rare diseases, more often a biopsy or scan for non-rare ones), and the cost of
removal followed the type of test in both.

**"Rare" does not mean "hard" in a case-report benchmark.** Rare cases were somewhat easier, and only when the diagnosis
was a single named disease. Many rare diseases are named syndromes with one telltale finding (a specific variant,
histology or antibody), so once that finding is shown there is essentially one answer. Non-rare conditions, by contrast,
usually reach a journal only when they present unusually, which leaves many look-alikes, and models missed them by a
wider margin. Rare-disease benchmarks built from case reports may therefore overstate how well models handle rarity
itself, because what makes a rare case solvable is the defining test the report supplies.

**Reasoning, with some help from memory when evidence is thin.** All three models solved more 2024 than 2026 cases from
the history alone, which fits partial memory of published cases and the roughly 10-point drop on newer cases reported by
LiveClin [11]. History-only accuracy on published cases therefore overstates clinical judgment. With the least evidence,
two models also overstated their confidence by 23-32 points; stated confidence could still help flag which answers to
review, but should not be read as a true probability.

**How a benchmark is built decides what it measures, and who looks best.** The FULL condition, which is how most
medical tests work, made all three models look excellent and similar, and the remaining differences were smaller than
the effect of grading rules, answer length or prompt wording. We therefore describe how the models behave rather than
rank them: Claude was more cautious and better calibrated when evidence was thin, GPT committed more readily, and Gemini
solved more cases from the history alone. Beside headline accuracy, diagnostic benchmarks should report accuracy without
the confirming test, a matched comparison with newer cases, a control set that differs only in the property of interest,
confidence when evidence is withheld, and how sensitive any model ranking is to grading.

**Future work: what do models rely on once the confirming test is gone?** After removing the decisive finding, models
still solved about half of the cases they had solved before. We do not yet know what they relied on. In rare diseases,
once a genetic result is removed, do models lean on the pattern of symptoms in the history, on supporting laboratory or
imaging findings, or on the typical patient for the disease? In non-rare conditions, do they fall back on how common each
candidate diagnosis is? Removing the remaining findings one at a time, asking models which findings drove their answer
and checking that against the removal results, and comparing their answers with the most frequent diagnoses for the
presentation would help answer this.

**Limitations.** (1) Grading is not final: 23% of answers split the grader panel and await human review; LLM graders are
not clinicians, and the counterfactual edits, confirming-test labels and 2026 cases also await human checks. (2) We tested
one mid-range model per company, and the "medium" reasoning setting is not the same across companies; top models may do
differently. (3) The case edits, decisive and confirming labels, counterfactuals and 2026 cases were all made by one OpenAI
model, and MedR-Bench itself was prepared with GPT-4o; we saw no GPT advantage on these items except a higher switch rate on
counterfactuals. (4) "Non-rare" means not listed in Orphanet; these are published case reports, not everyday practice, the
organ-system match was incomplete for neurology, and non-rare cases lack Orphanet synonyms for the automatic check that the
answer is not given away. (5) The 2026 vs 2024 comparison assumes the models were trained on data from before September
2026. (6) Outside the 100-case core, each case was run once. (7) We designed and coded the study with an AI coding
assistant from one of the tested companies (Claude). (8) Our original plan to compare a medical literature tool
(OpenEvidence) was dropped because access requires a verified clinician account. **Next steps:** add the human review,
study what models rely on without the confirming test, and repeat the decisive-finding test on cases not drawn from
published reports.

## References

[1] Singhal K, et al. Large language models encode clinical knowledge. *Nature* 620, 172-180 (2023).
[2] Nori H, et al. Can generalist foundation models outcompete special-purpose tuning? Case study in medicine. arXiv:2311.16452 (2023).
[3] McDuff D, et al. Towards accurate differential diagnosis with large language models. *Nature* 642, 451-457 (2025).
[4] Chen X, et al. RareBench: can LLMs serve as rare diseases specialists? *KDD* (2024). arXiv:2402.06341.
[5] Qiu P, et al. Quantifying the reasoning abilities of LLMs on clinical cases (MedR-Bench). *Nature Communications* 16 (2025).
[6] Duan M, et al. Do membership inference attacks work on large language models? *COLM* (2024). arXiv:2402.07841.
[7] Yang S, et al. Rethinking benchmark and contamination for language models with rephrased samples. arXiv:2311.04850 (2023).
[8] Zhu Y, et al. DiagnosisArena: benchmarking diagnostic reasoning for large language models. arXiv:2505.14107 (2025).
[9] Reese J, et al. Systematic benchmarking demonstrates LLMs have not reached the diagnostic accuracy of traditional rare-disease decision support tools. *Eur J Hum Genet* (2026). [check volume/pages]
[10] White C, et al. LiveBench: a challenging, contamination-limited LLM benchmark. *ICLR* (2025).
[11] Wang et al. LiveClin: a live clinical benchmark without leakage. arXiv:2602.16747 (2026). [check authors]
[12] Deng C, et al. Investigating data contamination in modern benchmarks for large language models. *NAACL* (2024).
[13] Ness RO, et al. MedFuzz: exploring the robustness of large language models in medical question answering. arXiv:2406.06573 (2024).
[14] Vishwanath K, et al. Medical large language models are easily distracted. arXiv:2504.01201 (2025).
[15] Yang et al. Compared to what? Baselines and metrics for counterfactual prompting. *COLM* (2026). arXiv:2605.01048. [check authors]
[16] Nori H, et al. Sequential diagnosis with language models. arXiv:2506.22405 (2025).
[17] Schmidgall S, et al. AgentClinic: a multimodal agent benchmark to evaluate AI in simulated clinical environments. arXiv:2405.07960 (2024).
[18] Li SS, et al. MediQ: question-asking LLMs and a benchmark for reliable interactive clinical reasoning. *NeurIPS* (2024).
[19] Johri S, et al. An evaluation framework for clinical use of large language models in patient interaction tasks. *Nature Medicine* 31, 77-86 (2025).
[20] Savage T, et al. Large language model uncertainty proxies: discrimination and calibration for medical diagnosis and treatment. *JAMIA* 32, 139-149 (2025).
[21] Griot M, et al. Large language models lack essential metacognition for reliable medical reasoning. *Nature Communications* (2025).
[22] Verga P, et al. Replacing judges with juries: evaluating LLM generations with a panel of diverse models. arXiv:2404.18796 (2024).
[23] Panickssery A, Bowman SR, Feng S. LLM evaluators recognize and favor their own generations. *NeurIPS* (2024).

## Appendix

**Table A0.** Share of cases correct (%) by model, condition and case set: first choice (95% CI) / top three (first run,
289 cases per set).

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

**Table A1.** Drop in first-choice accuracy (points, mean of three models, 95% CI) when the decisive finding is removed,
by type of decisive test. Test types were labeled automatically from the finding's name.

| Decisive test | Rare: cases, before → after, drop | Non-rare: cases, before → after, drop |
|---|---|---|
| Biopsy / pathology | 112, 86% → 46%, -40.2 (-48.8 to -31.8) | 127, 81% → 39%, -42.0 (-50.4 to -33.3) |
| Imaging | 47, 71% → 47%, -24.1 (-36.2 to -12.8) | 61, 74% → 51%, -23.5 (-33.9 to -14.2) |
| Genetic | 49, 89% → 52%, -37.4 (-49.0 to -27.2) | 18, 89% → 43%, -46.3 (-68.5 to -25.9) |
| Laboratory | 40, 82% → 56%, -25.8 (-37.5 to -15.8) | 25, 79% → 61%, -17.3 (-26.7 to -8.0) |
| Other | 41, 80% → 63%, -17.1 (-26.0 to -8.9) | 58, 65% → 45%, -20.1 (-29.3 to -11.5) |

**Table A2.** Agreement between LLM graders (all 28,112 graded answers). Self-preference (Match rate for their own
company's model minus the other graders' rate on the same answers): Claude -1.5, GPT -2.7, Gemini +1.7 points.
Leniency (share graded Match): Claude 19.1%, GPT 17.9%, Gemini 22.1%.

| Graders | Answers | Agreement | Cohen κ |
|---|---|---|---|
| Claude vs GPT | 28,112 | 86.8% | 0.78 |
| Claude vs Gemini | 28,112 | 85.4% | 0.77 |
| GPT vs Gemini | 28,112 | 81.9% | 0.71 |

**Table A3.** Full-case gap between models on rare cases (points, 95% CI) under different grading.

| Comparison | Grader panel | Strict rule | Answers cut to main diagnosis | Strict + cut |
|---|---|---|---|---|
| Claude - GPT | +4.8 (+0.7 to +9.0) | +0.3 (-4.5 to +4.8) | -3.8 (-9.0 to +1.0) | -6.9 (-12.5 to -2.1) |
| Claude - Gemini | +8.7 (+3.8 to +13.1) | +7.3 (+2.1 to +12.1) | -1.7 (-6.2 to +2.8) | -1.4 (-6.2 to +3.1) |
| GPT - Gemini | +3.8 (0.0 to +7.6) | +6.9 (+2.1 to +11.4) | +2.1 (-1.4 to +5.9) | +5.5 (+1.0 to +10.0) |

**Table A4.** Effect of removing the decisive finding with the strict grading rule (points; difference = rare minus
non-rare, 95% CI).

| Model | Rare | Non-rare | Difference |
|---|---|---|---|
| GPT | -34.9 | -30.1 | -4.8 (-13.1 to +3.5) |
| Gemini | -25.6 | -30.8 | +5.2 (-2.8 to +13.5) |
| Claude | -31.5 | -34.3 | +2.8 (-5.5 to +11.4) |

**Table A5.** Cases per organ system (tagged automatically; tags contain errors).

| Organ system | Rare | Non-rare |
|---|---|---|
| Brain and Nerves | 54 | 34 |
| Bones, Joints and Muscles | 40 | 43 |
| Blood, Heart and Circulation | 37 | 36 |
| Digestive System | 36 | 44 |
| Lungs and Breathing | 20 | 24 |
| Kidneys and Urinary System | 19 | 20 |
| Unclassified | 18 | 17 |
| Male Reproductive System | 13 | 14 |
| Endocrine System | 12 | 14 |
| Immune System | 12 | 5 |
| Eyes and Vision | 10 | 9 |
| Skin, Hair and Nails | 10 | 17 |
| Ear, Nose and Throat | 4 | 9 |
| Mouth and Teeth | 4 | 3 |

*Code, data and cost.* All cases, prompts, grader votes and analysis scripts are in the project
repository ([github.com/vondasan/rare-dx-eval](https://github.com/vondasan/rare-dx-eval); key scripts `03_run_api.py`, `05_score.py`, `09_perturb.py`, `10_robustness.py`,
`11_postcutoff.py`, `12_extensions.py`, `15_bias_checks.py`, `16_rare_vs_nonrare.py`, `17_figures.py`). Raw model responses (about 100 MB) are not in the repository and are
available from the authors. Changes to the original plan are logged in `docs/DEVIATIONS.md`.
