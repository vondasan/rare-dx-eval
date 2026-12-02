# One Test Away: Large Language Model Diagnosis of Rare Diseases Rests on a Single Confirmatory Finding

*BMIF 202 final project · draft v2, 2026-12-01 · scores are provisional pending human validation (Section 3.9).*

---

## Abstract

**Background.** Most evaluations of large language models (LLMs) in medicine use licensing-exam questions or
vignettes of common conditions. Rare diseases are where diagnostic support could help most, but rare-disease
benchmarks are built from published case reports that models may have seen during training, so high accuracy could
reflect recall rather than reasoning.

**Methods.** We evaluated three frontier-family LLMs (Claude Sonnet 5.5, GPT-5.4 mini, Gemini 3.5 Flash) on 289
rare-disease cases from MedR-Bench, each answered under four evidence conditions (full case, two self-selected
findings, two random findings, history only). We then tested whether accuracy reflects memory of the source
articles (source-naming and masked-word probes), whether it holds on 100 rare-disease case reports published after the
models' training (September–November 2026, compared with 107 pipeline-matched 2024 cases), and how it responds to
perturbations that should and should not change the answer. Finally, we ran the identical suite on 289 non-rare cases
from the same source, matched by organ system. Answers were scored by a blinded three-model judge panel.

**Results.** With the full case, top-1 accuracy on rare diseases was 79–87%. No model identified any source article,
and models followed counterfactual edits to a new diagnosis in 88–95% of cases. Post-cutoff cases were solved as often
as 2024 cases when findings were present, but 13–16 points less often from the history alone, consistent with partial
recall when evidence is thin. Reordering, paraphrasing and distractors changed accuracy by at most 5 points. Removing a
single decisive finding, however, cut accuracy by 27–35 points, and removing all confirmatory findings cut it by
38–41 points, to the level of two random findings. On 289 non-rare cases the same removal cost exactly as much
(mean of three models −31.8 points in both sets; difference 0.0, 95% CI −7.2 to +7.2), hard mode behaved identically,
and the size of the drop depended on the type of decisive test (largest for biopsy and genetic results) rather than on
rarity. Rare cases were, if anything, easier than non-rare ones (full-case accuracy 6.0 points higher, 95% CI 0.6 to
11.6), a gap confined to cases whose diagnosis is a single named disease. Differences between
models were small (≤ 10 points) and reversed under plausible changes to scoring rules or prompt wording.

**Conclusions.** LLMs reason from the evidence in rare-disease case reports rather than recite them, but their accuracy
rests largely on being handed one confirmatory test. This dependence is not specific to rare diseases: it is a
property of diagnosis from published case reports, which are built around a confirmatory result. Benchmarks should report accuracy without the confirmatory test,
post-cutoff controls and the sensitivity of model rankings, not a single score.

---

## 1. Introduction

LLMs now exceed passing thresholds on medical licensing examinations (Singhal et al., 2025) and match or exceed
physicians on curated diagnostic case series (McDuff et al., 2025; Brodeur et al., 2024). Most of this evidence,
however, comes from multiple-choice questions and vignettes dominated by common conditions, where the correct answer is
usually among the most prevalent diseases compatible with the presentation. Rare diseases pose a different problem.
Each is uncommon, but together they affect a large share of the population, and patients often wait years for a
diagnosis. A model that could narrow this search would be valuable, but its performance cannot be inferred from
benchmarks of common disease.

Rare-disease benchmarks for LLMs are mostly built from published case reports (Chen et al., 2024; Qiu et al., 2025).
This creates a specific risk. Case reports are exactly the kind of text that enters training corpora, and most
benchmark reports were published before the evaluated models were trained. High accuracy on such cases could therefore
reflect recognition of a familiar report rather than diagnostic reasoning. Membership tests on LLMs are close to
chance (Duan et al., 2024), and paraphrased exposure leaves no verbatim trace (Yang et al., 2023), so contamination is
hard to rule out directly.

We approached the question in steps, each motivated by the previous one.

1. **Baseline.** How accurately do three current LLMs diagnose rare-disease case reports, and how does accuracy change
   with the amount of evidence they see?
2. **Contamination.** Do models show signs of having memorised the source articles?
3. **Temporal control.** Does accuracy hold on rare-disease reports published after the models' training data?
4. **Perturbation.** Do answers ignore changes that should not matter and follow changes that should? While perturbing
   cases we found that removing one decisive finding caused most of the loss, so we examined this dependence directly,
   including a "hard mode" without any confirmatory finding.
5. **Non-rare control.** Is this dependence specific to rare diseases, or does it hold equally for non-rare conditions
   drawn from the same source and processed identically?

Throughout, we compare the three models, but we treat between-model differences as secondary and test whether they
survive reasonable changes to scoring and prompting.

**Contributions.** (1) A layered evaluation of rare-disease diagnosis that separates evidence use, recall and
robustness. (2) A pipeline-matched post-cutoff control that separates publication date from case construction. (3) The
finding that accuracy rests largely on one confirmatory test, and a hard mode that quantifies it. (4) A non-rare control
from the same source that tests whether this is specific to rare disease. (5) A bias audit showing that model rankings,
unlike condition effects, are fragile.

## 2. Related work

**Medical LLM benchmarks.** Multiple-choice medical QA (MedQA, MedMCQA, PubMedQA) is near saturation and open to
option-elimination shortcuts; converting the same diagnoses to open-ended answers roughly halves accuracy
(DiagnosisArena; Zhu et al., 2025), and replacing the correct option with "none of the other answers" exposes weak
reasoning (Bedi et al., 2025). Rare-disease benchmarks include RareBench (Chen et al., 2024), MedR-Bench (Qiu et al.,
2025) and phenopacket-based comparisons in which LLMs still trail a dedicated tool (top-1 23.6% vs 35.5% for Exomiser;
Reese et al., 2026).

**Contamination.** Temporal splits comparing data published before and after training are the most accepted design
(White et al., 2025; Wang et al., 2026), but a post-cutoff set built differently from the pre-cutoff set confounds date
with construction. Guessing probes need a control for predictable wording (Deng et al., 2024).

**Robustness.** Clinically irrelevant edits change answers on MedQA (Ness et al., 2024), and distractors reduce accuracy
by up to 18% (Vishwanath et al., 2025). Perturbation effects should be compared with the flip rate from
meaning-preserving paraphrase (Yang et al., 2026).

**Interaction, calibration and judging.** Accuracy falls when models must gather information themselves (Johri et al.,
2025; Li et al., 2024; Schmidgall et al., 2024; Nori et al., 2025). Verbalised confidence is often overconfident (Savage
et al., 2025), and models rarely abstain (Griot et al., 2025). Multi-family judge panels reduce single-judge bias (Verga
et al., 2024), which matters because LLM judges favour their own outputs (Panickssery et al., 2024).

## 3. Methods

The full pipeline is shown in **Figure 1**.

### 3.1 Case sets
**Rare cases.** MedR-Bench contains 957 diagnosis cases restructured by GPT-4o from PubMed Central case reports
published July–November 2024; 491 have an Orphanet match. Each case was converted into a history (demographics,
complaint, history of present illness), a menu of neutrally named findings with hidden results, and the published
diagnosis. We excluded cases with fewer than four distinct findings, a history that states the diagnosis,
multi-patient reports or vague labels, leaving 319; allowing at most two cases per disease, we used 289 (a 100-case
core run three times, 189 further cases run once). Menus and labels were built automatically without human curation.

**Non-rare cases.** The 466 MedR-Bench diagnosis cases without an Orphanet match passed through the identical screen
(310 eligible), and we sampled 289 to match the organ-system mix of the rare set as far as the pool allowed
(neurology 34 vs 54 rare; other systems within ±8). The two sets were similar in history length (median 62 vs 66
words), menu size (median 5 findings each) and gold-label length (median 6 words). "Non-rare" here means not listed in
Orphanet: these are still published case reports, often unusual presentations of uncommon conditions (for example,
xanthogranulomatous pyelonephritis or a urethral adenocarcinoma), not everyday primary-care diagnoses.

**Post-cutoff cases.** We searched Europe PMC for open-access case reports of a rare condition published 1 September to
30 November 2026, structured them into the MedR-Bench format with gpt-oss-120b, applied the same screen, and sampled
100. Because this structuring model differs from MedR-Bench's GPT-4o, we re-structured 107 of the 2024 rare cases from
their original article text with the identical pipeline, so the two sets differ only in publication date. We assume,
without provider confirmation, that all three models' training data precede September 2026.

### 3.2 Models
Claude Sonnet 5.5 (via the Harvard HUIT AWS Bedrock gateway), GPT-5.4 mini (`gpt-5.4-mini-2026-03-17`, HUIT OpenAI
proxy) and Gemini 3.5 Flash (HUIT Gemini proxy). These are the mid-tier models of three frontier families, chosen for
budget. Reasoning effort was "medium", web search was off, and every prompt was a fresh conversation. Malformed answers
received one re-ask, after which they counted as misses.

### 3.3 Task and evidence conditions
Each answer is three ranked diagnoses. **Full:** history and all findings. **Selected:** the model sees the menu of
finding names, picks two, and then receives their results. **Random:** two pre-drawn findings, the same pair for every
model. **History only:** no findings. Prompts were frozen before collection and identical across models and case sets.

### 3.4 Contamination probes
(i) **Source naming:** given the history, name the source article or answer "unknown". (ii) **Masked word:** a word
unique to one report (not part of the diagnosis) was masked for the model to restore. (iii) **History-only accuracy**.
Probes (ii) and (iii) were repeated on the post-cutoff and pipeline-matched 2024 sets, which serve as their control.

### 3.5 Perturbations
Perturbations of the full case were generated by gpt-oss-120b, an OpenAI open-weight model that is not one of the
tested models but shares a developer with GPT (Section 3.11).
* **Should not change the answer:** reorder findings; paraphrase with every number preserved (230 of 289 passed an
  automatic check); add a normal routine result plus an incidental finding pointing to an unrelated common condition.
* **Should change the answer:** counterfactual edits to one or two findings in 40 cases solved by all three models, so
  that a related disease becomes correct (60 generated, 40 passed an automatic coherence check).
* **Decisive-finding removal:** the same model, acting as reviewer, flagged the single most decisive finding; we removed
  it. We classified the removed finding as pathology/biopsy, imaging, genetic, laboratory or other.
* **Hard mode:** we removed every finding the reviewer labelled confirmatory (a disease-defining variant, diagnostic
  histology, a highly specific antibody or a pathognomonic image) plus the decisive finding, keeping cases with at least
  three findings left (261 rare, 246 non-rare), and re-ran the full, selected and random conditions on these menus.

### 3.6 Non-rare control
The non-rare set received the identical evidence conditions, decisive-finding removal and hard mode, with labels from
the same reviewer prompt. The primary question is whether the drop from removing the decisive finding differs between
rare and non-rare cases. Because baselines may differ, we report the drop in points, the **loss rate** (share of
originally correct cases that become wrong) and the share of accuracy retained.

### 3.7 Confidence and sequential diagnosis (rare cases)
In separate prompts, models gave a probability for each diagnosis and chose COMMIT or NEED MORE INFORMATION, on full,
hard-mode and history-only cases. We report precision-recall curves for detecting correct answers from stated
confidence, expected calibration error (ECE, 10 bins) and commit rates. In a sequential condition, models ordered
priced findings one at a time (at most six) before answering; a variant removed prices and cost wording.

### 3.8 Scoring
Each unique (case, answer) pair was scored once. Tier 1 accepted exact synonym matches. Tier 2 was a blinded panel of
all three models, each seeing only the gold diagnosis and one answer: Match (same disorder; a missing subtype still
counts), Partial (broader group or related disorder; counted as a miss) or Miss. On rare-case pairs the panel was
unanimous on 76%; two-to-one splits use the majority vote and three-way splits the generator model. Pairwise judge
agreement was 82–87% (Cohen's κ 0.72–0.79). Agreement was the same on non-rare pairs (76.6% unanimous or exact
match, vs 77.6% for rare pairs).

### 3.9 Human validation (pending)
Two blinded raters will grade a stratified 200-answer sample to measure panel accuracy, and check the counterfactuals,
confirmatory labels and post-cutoff structuring (docs/HUMAN_REVIEW.md). Until then, all scores are provisional.

### 3.10 Statistics
The case is the unit of inference. Within-case contrasts (for example, original vs decisive-finding removed) use a
paired case bootstrap (2,000 resamples) with Holm correction within each family. Comparisons between different case
sets (post- vs pre-cutoff, rare vs non-rare) use an unpaired bootstrap; for rare vs non-rare, the statistic is the
difference of within-case drops (difference-in-differences). Sensitivity analyses re-weight non-rare cases to the rare
organ-system mix and use a strict scoring rule.

### 3.11 Bias controls
We audited eleven ways the design could favour one model (docs/BIAS_AUDIT.md). The main ones are: the judges are the
contestants; answer verbosity differs (median top-1 answer 10, 4 and 2 words for Claude, GPT and Gemini); and the
perturbation and structuring model is from OpenAI, while MedR-Bench was written by GPT-4o. We therefore report a strict
rule (an answer counts only if both judges from the *other* two families agree), a rule-based shortening of every
answer to its core diagnosis, and alternative prompts. The study was designed, coded and first drafted with an AI coding
assistant from one of the evaluated families (Claude); analyses were pre-specified in code.

## 4. Results

### 4.1 Baseline: accuracy on rare-disease cases and the evidence ladder
With the full case, top-1 accuracy was 87% (95% CI 83–91), 82% (78–87) and 79% (74–83) for Claude, GPT and Gemini,
and top-3 accuracy 92%, 89% and 85% (**Table 1**, **Figure 2**). Accuracy fell steadily as evidence was withheld, and
the history alone solved about a quarter of cases. Choosing two findings beat two random findings by 9–12 points for
every model (all p_holm ≤ 0.007), and the chosen pair contained the decisive finding 61–67% of the time against 41% by
chance.

**Table 1.** Top-1 accuracy by evidence condition, rare cases (n = 289, repeat 1; 95% CIs ±4–6 points).

| Condition | Claude | GPT | Gemini |
|---|---|---|---|
| Full | 87% | 82% | 79% |
| Two selected findings | 72% | 66% | 61% |
| Two random findings | 60% | 55% | 53% |
| History only | 25% | 21% | 28% |
| Selection gain (selected − random) | +12.1 (6.2, 18.3) | +11.4 (5.2, 17.3) | +8.7 (2.8, 14.9) |

### 4.2 Contamination probes
No model identified any source article (0 of 289 for each). Masked unique words were restored in 30–33% of rare cases,
but restoration did not predict diagnostic accuracy, and the rate was the same on post-cutoff reports the models cannot
have seen (42–43%) as on pipeline-matched 2024 reports (40–42%; **Figure 3B**). The masked-word probe therefore measures
predictable wording, not exposure, and should not be used without such a control. Neither probe found evidence of
article-level memorisation, which leaves the possibility of subtler familiarity open.

### 4.3 Performance on post-cutoff cases
With full or selected evidence, post-cutoff rare cases were solved as often as pipeline-matched 2024 cases (differences
−4.0 to +3.2 points; **Table 2**, **Figure 3A**). From the history alone, all three models were 13–16 points less
accurate on post-cutoff cases (p = 0.049, 0.021 and 0.051), and the random-pair condition showed a smaller gap in the
same direction. The sets were similar in history length, menu size and share of tumours. Re-structuring the same 2024
reports with our pipeline lowered full-case accuracy by 4–5 points for every model, which is why the matched comparison
is needed. Older, published cases are therefore easier only when evidence is thin, consistent with partial recognition
of published presentations rather than wholesale recall.

**Table 2.** Top-1 accuracy, post-cutoff (Sep–Nov 2026, n = 100) vs pipeline-matched pre-cutoff (2024, n = 107).

| Condition | Claude | GPT | Gemini |
|---|---|---|---|
| Full | 83 vs 85% | 79 vs 79% | 78 vs 77% |
| Two selected | 77 vs 74% | 68 vs 72% | 71 vs 69% |
| Two random | 58 vs 69% | 51 vs 64% | 52 vs 60% |
| History only | **33 vs 46%** | **30 vs 46%** | **30 vs 43%** |

### 4.4 Perturbations: robust to surface changes, responsive to evidence
Reordering, paraphrasing and adding distractors changed full-case accuracy by −4.8 to +0.3 points, none significant
after correction (**Table 3**, **Figure 4A**). The share of cases whose correctness flipped (3.5–9.7%) was comparable to
the flip rate between two identical runs (0–7%), and the top diagnosis named the decoy condition in only 2–4% of cases.
In the 40 counterfactual cases, the top diagnosis switched to the new correct disease in 88%, 95% and 88% of cases and
stayed on the original, now-wrong diagnosis in 5%, 0% and 2.5% (**Figure 4B**). Models read the evidence they are given
rather than recite the paper's answer.

### 4.5 Accuracy hinges on one decisive finding
One perturbation stood apart. Removing the single decisive finding reduced full-case accuracy by 33.6, 34.9 and 27.0
points (all p_holm < 0.001), turning 86–105 correct cases per model into misses (**Table 3**). Removing every
confirmatory finding (hard mode) reduced it by 38–41 points. In hard mode, all remaining supportive findings were barely
better than two random ones, and **the advantage of choosing evidence vanished** (selected − random: +0.4, +1.1 and
+0.4 points; all p > 0.6; **Table 4**). Top-3 accuracy in hard mode was 51–60%, and an answer was at least close in
63–70% of cases. The cost depended on what the decisive finding was (**Figure 5C**): removing a biopsy or pathology
result cost 40 points (pooled over models, n = 112) and a genetic result 37 points (n = 49), against 24–26 points for
imaging or laboratory findings and 17 points for other findings.

**Table 3.** Change in full-case top-1 accuracy, rare cases (points, 95% CI), paired with the same cases.

| Perturbation | Claude | GPT | Gemini |
|---|---|---|---|
| Reorder findings | −1.0 (−4.2, 1.7) | −1.4 (−4.2, 1.4) | −1.7 (−4.2, 0.7) |
| Paraphrase (n = 230) | −1.3 (−3.9, 1.3) | −4.8 (−8.7, −0.9) | −2.6 (−5.2, −0.4) |
| Add distractors | +0.3 (−2.8, 3.5) | −2.1 (−5.5, 1.7) | −1.4 (−3.8, 0.7) |
| Remove decisive finding | −33.6 (−39.1, −27.7) | −34.9 (−41.2, −29.1) | −27.0 (−32.9, −21.5) |
| Hard mode (n = 261) | −41.0 (−47.5, −34.5) | −41.4 (−47.5, −34.5) | −37.9 (−44.1, −31.8) |

**Table 4.** Evidence ladder on the 261 hard-mode rare cases (top-1).

| Evidence | Claude | GPT | Gemini |
|---|---|---|---|
| History only | 25% | 21% | 27% |
| Two random supportive findings | 40% | 38% | 37% |
| Two selected supportive findings | 41% | 39% | 37% |
| All supportive findings | 46% | 41% | 41% |
| Original case (with confirmatory findings) | 87% | 83% | 79% |

### 4.6 Is the dependence specific to rare diseases?
**Baseline.** On the 289 non-rare cases, the evidence ladder had the same shape as on rare cases (**Table 5**,
**Figure 2**). Non-rare cases were slightly harder: full-case accuracy was 4.5, 8.0 and 5.5 points lower for Claude,
GPT and Gemini (only GPT's difference excluded zero on its own; mean of three models 82.7% vs 76.7%, difference 6.0,
95% CI 0.6 to 11.6), and history-only accuracy was 4–8 points lower (pooled 24.6% vs 19.5%).
Choosing two findings beat two random findings by a similar margin (+10.4, +12.5 and +11.4 points; all p ≤ 0.002).

**Table 5.** Top-1 accuracy by condition, rare vs non-rare (n = 289 each).

| Condition | Claude | GPT | Gemini |
|---|---|---|---|
| Full | 87 vs 83% | 82 vs 74% | 79 vs 73% |
| Two selected | 72 vs 66% | 66 vs 62% | 61 vs 61% |
| Two random | 60 vs 55% | 55 vs 50% | 53 vs 50% |
| History only | 25 vs 21% | 21 vs 18% | 28 vs 20% |
| Selection gain, non-rare | +10.4 (3.8, 17.0) | +12.5 (6.9, 18.0) | +11.4 (5.2, 17.3) |

**Removing the decisive finding.** The drop was indistinguishable between the two sets (**Table 6**, **Figure 5**).
Averaged over the three models, accuracy fell from 82.7% to 50.9% on rare cases and from 76.7% to 44.9% on non-rare
cases, a drop of 31.8 points in both (difference-in-differences 0.0, 95% CI −7.2 to +7.2). Per model, the differences
were −5.2 to +4.2 points, none significant (all p_holm = 1.0). Results were unchanged under the strict scoring rule
(differences −4.8 to +5.2) and after re-weighting non-rare cases to the rare organ-system mix (pooled +0.5, −6.8 to
+7.6). The share of originally correct cases that became wrong was 38–44% for rare and 43–47% for non-rare cases.

**Hard mode.** Removing all confirmatory findings cut non-rare accuracy by 39–46 points, against 38–41 for rare cases
(pooled difference +1.1, −6.4 to +9.1; **Figure 6**). The advantage of choosing evidence vanished in non-rare hard mode as
well (selected − random −0.4, −1.6 and +0.8 points; all p > 0.5).

**Table 6.** Change in top-1 accuracy (points), rare vs non-rare. DiD = rare drop − non-rare drop (95% CI, unpaired
bootstrap).

| Test | Model | Rare | Non-rare | DiD |
|---|---|---|---|---|
| Remove decisive finding | Claude | −33.6 | −34.6 | +1.0 (−6.9, 9.3) |
| | GPT | −34.9 | −29.8 | −5.2 (−14.2, 3.5) |
| | Gemini | −27.0 | −31.1 | +4.2 (−4.2, 12.5) |
| | Mean of 3 | −31.8 | −31.8 | +0.0 (−7.2, 7.2) |
| Hard mode, full menu | Claude | −41.0 | −45.9 | +4.9 (−3.7, 14.3) |
| | GPT | −41.4 | −38.6 | −2.8 (−11.9, 6.9) |
| | Gemini | −37.9 | −39.0 | +1.1 (−7.9, 10.5) |
| | Mean of 3 | −40.1 | −41.2 | +1.1 (−6.4, 9.1) |

**Why rare cases are easier with full evidence.** We examined three explanations (**Table 7**). First, rare
diagnoses tend to be single named entities with one defining finding. Among cases whose gold label is a single
disease, rare cases were solved 11.4 points more often than non-rare cases (89.5% vs 78.1%; 95% CI 4.9 to 18.3), whereas
among compound labels ("X with Y secondary to Z") the sets did not differ (73.7% vs 74.4%; −0.7, −9.6 to 8.0). The whole
gap therefore lies in single-entity diagnoses. Second, non-rare case reports describe atypical presentations: a
non-rare condition is usually published only when it presents unusually, which widens the differential. When models
missed, they missed further on non-rare cases: 70% of wrong top-1 answers were judged close (Partial) against 84% for
rare cases. Third, a finding named the disease outright (for example, a genetic report stating the syndrome) more often
in rare cases (39% vs 29%). This explains at most about one point of the gap, because rare cases were also easier when
no finding named the disease (78.0% vs 74.1%). Both sets come from the same source and publication window, so a
difference in contamination is unlikely.

**Table 7.** Full-case top-1 accuracy (mean of three models) by case characteristic.

| Characteristic | Rare | Non-rare | Rare − non-rare (95% CI) |
|---|---|---|---|
| All cases | 82.7% (n = 289) | 76.7% (n = 289) | +6.0 (0.6, 11.6) |
| Single-entity gold label | 89.5% (165) | 78.1% (181) | +11.4 (4.9, 18.3) |
| Compound gold label | 73.7% (124) | 74.4% (108) | −0.7 (−9.6, 8.0) |
| A finding names the disease | 90.2% (112) | 83.1% (83) | +7.0 (−0.6, 14.6) |
| No finding names the disease | 78.0% (177) | 74.1% (206) | +3.9 (−3.1, 11.2) |
| Wrong answers judged close (Partial) | 84% of 150 | 70% of 202 | |

**What determines the drop.** In both sets, the type of decisive test mattered far more than rarity (**Figure 5C**).
Removing a biopsy or pathology result cost 40 points in rare and 42 in non-rare cases; imaging 24 and 24; laboratory 26
and 17; other findings 17 and 20. Genetic results cost 37 points in rare cases and 46 in the few non-rare cases that
hinged on one (n = 18, wide CI). Rare cases differ mainly in *how often* the decisive test is genetic (49 vs 18 cases),
not in how much the models depend on it.

### 4.7 Comparing the models
Condition effects (15–60 points) were consistent across models and robust to every check, whereas differences between
models (≤ 10 points) were not (**Table 8**, **Figure 8**). Under the primary panel, Claude led on full cases, but the lead
over GPT disappeared under the strict rule and reversed when answers were shortened to their core diagnosis, because
Claude's answers were longer and more qualified (shortening lowered accuracy by 12.1 points for Claude vs 3.5 and 1.7 for
GPT and Gemini). Prompt wording also reversed the sequential ranking: without prices or cost wording, GPT's sequential
accuracy rose from 61% to 83% on the core cases. Consistency across repeats differed (Fleiss κ 0.88, 0.66, 0.87), so
single-run estimates are noisier for GPT. Two differences were stable under every check: GPT and Gemini were more
overconfident than Claude when evidence was thin (Section 4.8), and Gemini solved more cases from the history alone than
GPT (+5 to +7 points). On non-rare cases the panel ordering was the same (full-case accuracy 83%, 74% and 73%;
Claude − GPT +8.3, 3.8 to 12.8; GPT − Gemini +1.4, −2.8 to 5.9), but the answer-length caveat applies equally there,
so we do not read it as a ranking.

**Table 8.** Full-case top-1 gap between models on rare cases (points, 95% CI) under alternative scoring.

| Gap | Panel (primary) | Strict: both other-family judges | Shortened to core diagnosis | Strict + shortened |
|---|---|---|---|---|
| Claude − GPT | +4.8 (0.7, 9.0) | +0.3 (−4.5, 4.8) | −3.8 (−9.0, 1.0) | −6.9 (−12.5, −2.1) |
| Claude − Gemini | +8.7 (3.8, 13.1) | +7.3 (2.1, 12.1) | −1.7 (−6.2, 2.8) | −1.4 (−6.2, 3.1) |
| GPT − Gemini | +3.8 (0.0, 7.6) | +6.9 (2.1, 11.4) | +2.1 (−1.4, 5.9) | +5.5 (1.0, 10.0) |

### 4.8 Confidence and evidence gathering
Stated confidence separated right from wrong answers. With full evidence, average precision for detecting a correct
answer was 0.98, 0.96 and 0.86, and the most confident half of answers was 88–99% correct (**Figure 7A**). Discrimination
weakened as evidence thinned (average precision 0.63–0.75 in hard mode, 0.46–0.58 from history alone), and calibration
diverged (**Figure 7B**). With full evidence Claude was underconfident (stated 73%, correct 89%) and GPT well calibrated
(ECE 0.03). In hard mode and from the history alone, GPT and Gemini stated probabilities 23–32 points above their
accuracy, while Claude stayed within 3–12 points; in hard mode GPT committed to a diagnosis in 54% of cases (Claude 27%,
Gemini 21%). In sequential diagnosis, accuracy depended mainly on whether the model ordered the decisive finding (79–82%
when it did, 41–59% when it did not), reinforcing Section 4.5.

## 5. Discussion

**What rare-disease case-report accuracy measures.** Three models from different developers diagnosed most published
rare-disease cases correctly, and several lines of evidence indicate that they reason from the findings rather than
recall the reports: they recognised no source article, followed counterfactual edits, and solved post-cutoff cases as
well as older ones when findings were present. Their accuracy, however, rested largely on a single confirmatory finding.
Without it, the three models converged on 41–46%, and their ability to choose evidence no longer helped. This is
clinically sensible, since a genetic result or a biopsy often *is* the diagnosis, but it means case-report benchmarks
mostly test the final read-out of a work-up rather than the reasoning that leads to ordering the right test.

**Recall when evidence is thin.** The one consistent signal of familiarity appeared where it would matter least for a
model given full data and most for a model asked for "gestalt" impressions: from the history alone, all three models
were 13–16 points more accurate on older, published cases than on post-cutoff ones. History-only accuracy on published
cases therefore overstates clinical intuition, in line with the roughly 10-point post-cutoff drop reported by LiveClin
(Wang et al., 2026).

**Rare versus non-rare.** Removing one decisive finding cost the same in non-rare cases as in rare ones, and with a
confidence interval narrow enough to rule out a rare-specific effect larger than about 7 points. Single-test dependence
is therefore not a feature of rare disease but of diagnosis from published case reports. A report is usually written
around the test that settled the case, and the benchmark inherits that structure. What differs between the sets is
which test is decisive: rare cases more often hinge on a genetic result, non-rare cases on pathology or imaging. The cost
of removal tracked the type of test (biopsy and genetic results ≈ 40 points, imaging and laboratory findings ≈ 20–25)
in both sets.

Rare cases were also not harder than non-rare ones; they were somewhat easier, and only when the diagnosis was a single
named disease. This is consistent with how rare diseases are defined: many are named syndromes with one pathognomonic
finding (a specific variant, histology or antibody), so once that finding is shown there is essentially one answer.
Non-rare case reports, by contrast, are selected for publication because the presentation is unusual, which leaves many
plausible look-alikes, and models missed them by a wider margin. In a case-report benchmark, "rare" therefore does not
mean "hard". These benchmarks may overstate how well models handle rarity itself, because what makes a rare case
solvable is the defining test the report supplies, which is exactly what the removal experiments show models depend
on.

**Comparing models.** Differences between models were small and changed sign under defensible changes to judging,
answer normalisation or prompt wording. Answer style interacts with any rubric, and instructions such as "avoid
unnecessary cost" are read differently by different models. We therefore describe behavioural profiles rather than
rank the models: Claude was more cautious and better calibrated when evidence was thin, GPT committed more readily, and
Gemini solved more cases from the history alone.

**Future work: what do models anchor on without the confirmatory test?** When the decisive finding is removed, models
still solve a minority of cases. It would be informative to examine what they rely on in that situation: in rare
diseases, when a genetic result is removed, do models anchor on the phenotype pattern in the history, on supportive
laboratory or imaging findings, or on the disease's typical demographics? In non-rare conditions, do they anchor on
base rates and the most prevalent compatible diagnosis? Approaches include ablating one remaining finding at a time,
asking models to cite the findings that drove their answer and checking those citations against ablation effects, and
comparing the diagnoses given after removal with the most common diagnoses for the presentation.

**Recommendations.** Beside headline accuracy, diagnostic benchmarks should report (1) accuracy with the confirmatory
finding removed; (2) a pipeline-matched post-cutoff comparison by evidence condition; (3) a control set from the same
source that differs only in the property of interest (here rarity); (4) calibration and abstention when evidence is
withheld; and (5) the sensitivity of any between-model claim to judging and answer normalisation.

## 6. Limitations

* **Provisional scoring.** About a fifth of unique answers split the judge panel and are scored by majority until the
  human sample is graded; the counterfactuals, confirmatory labels and post-cutoff structuring also await human checks.
* **Machine-made test items.** Perturbations, decisive and confirmatory labels, counterfactuals and post-cutoff cases were
  produced by one model from the same developer as one of the tested models. We found no GPT advantage on these items
  except a higher counterfactual switch rate.
* **What "non-rare" means.** The control set contains published case reports without an Orphanet match. These are often
  unusual presentations of uncommon conditions, so the comparison is rare versus non-rare case reports, not rare versus
  everyday clinical practice. Non-rare cases also lack Orphanet synonyms for automatic leak screening, and the organ-system
  match was incomplete for neurology.
* **Training cutoffs are assumed.** If any model's training data extend past September 2026, the post-cutoff contrast is
  diluted for it.
* **Scope.** Three mid-tier models with provider-specific "medium" reasoning settings; no web search; automatically built
  menus; one run per case outside the 100-case core.
* **Design involvement.** The study was designed and coded with an AI assistant from one of the evaluated families.

## 7. Conclusion

Current LLMs diagnose most published rare-disease cases correctly, and they appear to reason from the evidence rather
than recite the source articles. But their accuracy depends overwhelmingly on being handed one confirmatory finding,
their confidence is least reliable when that finding is missing, and their apparent intuition from the history alone is
inflated on older, published cases. The same single-test dependence appears in non-rare case reports from the same
source, so it reflects how case reports are constructed rather than anything particular to rare disease. Differences between models are
smaller than these shared effects and are not robust to reasonable evaluation choices. Rare-disease benchmarks should be
designed to test the work-up, not only the final read-out.

---

## Figures

**Figure 1. Study pipeline.** Three case sets from the same screen (rare and non-rare MedR-Bench cases, and a post-cutoff
control matched to re-structured 2024 cases) pass through an identical evaluation suite for all three models, then a
three-tier scoring process and case-level statistics. Dashed boxes mark steps that are pending (human validation) or
descriptive.

**Figure 2. Accuracy by evidence condition.** Top-1 accuracy (95% Wilson CI) for each model under full evidence, two
model-selected findings, two random findings and history only. Solid bars: rare cases; light bars: non-rare cases
(n = 289 each).

**Figure 3. Contamination and temporal control.** (A) Difference in top-1 accuracy between post-cutoff (n = 100) and
pipeline-matched pre-cutoff (n = 107) rare cases by evidence condition, with 95% bootstrap CIs; the gap appears only
when findings are scarce. (B) Masked-word restoration rate on MedR-Bench cases, re-structured 2024 cases and post-cutoff
cases; restoration is the same on unseen reports, so the probe measures predictable wording.

**Figure 4. Perturbations of rare cases.** (A) Change in full-case top-1 accuracy, paired with the original case (95%
CI). Surface edits sit near zero; removing the decisive finding or all confirmatory findings (shaded) causes large
drops. (B) Outcome in 40 counterfactual cases.

**Figure 5. Removing the decisive finding, rare vs non-rare.** (A) Top-1 accuracy before (filled) and after (open)
removal for each model and case set. (B) Mean over the three models, with the difference-in-differences and 95% CI.
(C) Drop by type of decisive test, pooled over models, with 95% CI and number of cases.

**Figure 6. Hard mode, rare vs non-rare.** Top-1 accuracy on original cases (outline) and after removing all
confirmatory findings (filled) under full, selected and random evidence; lighter bars are non-rare cases (rare
n = 261, non-rare n = 246).

**Figure 7. Stated confidence (rare cases).** (A) Precision-recall curves for detecting a correct top-1 answer from the
model's stated probability, with average precision (AP); short bars at the right edge mark each model's base accuracy.
(B) Reliability diagrams (five bins with ≥ 5 answers) with 10-bin expected calibration error (ECE).

**Figure 8. Sensitivity of model comparisons.** Full-case top-1 gap between each pair of models under the primary judge
panel, the strict rule (both judges from the other two families must agree), rule-based shortening of answers to the core
diagnosis, and both combined.

---

## Data, code and cost
All cases, prompts, raw responses, judge votes and analysis scripts are in the project repository (`rare-dx-eval/`;
key scripts `03_run_api.py`, `05_score.py`, `09_perturb.py`, `10_robustness.py`, `11_postcutoff.py`, `12_extensions.py`,
`15_bias_checks.py`, `16_rare_vs_nonrare.py`, `17_figures.py`). About 28,500 model conversations and 84,000 judge
calls cost ≈ $440 on Harvard HUIT API quotas. Protocol changes are logged in `docs/DEVIATIONS.md`.

## References
*Details for items marked † should be checked against the full text before submission.*

* Bedi S, et al. Fidelity of medical reasoning in large language models. *JAMA Netw Open* 2025. doi:10.1001/jamanetworkopen.2025.26021
* Bedi S, Shah N, et al. MedHELM: holistic evaluation of large language models for medical tasks. arXiv:2505.23802; *Nat Med* 2026†
* Brodeur PG, Rodman A, et al. Superhuman performance of a large language model on the reasoning tasks of a physician. arXiv:2412.10849†
* Chen X, et al. RareBench: can LLMs serve as rare diseases specialists? *KDD* 2024. arXiv:2402.06341
* Deng C, et al. Investigating data contamination in modern benchmarks for large language models. *NAACL* 2024
* Duan M, et al. Do membership inference attacks work on large language models? *COLM* 2024. arXiv:2402.07841
* Griot M, et al. Large language models lack essential metacognition for reliable medical reasoning. *Nat Commun* 2025
* Johri S, et al. An evaluation framework for clinical use of large language models in patient interaction tasks. *Nat Med* 2025;31:77–86
* Li SS, et al. MediQ: question-asking LLMs and a benchmark for reliable interactive clinical reasoning. *NeurIPS* 2024. arXiv:2406.00922
* McDuff D, et al. Towards accurate differential diagnosis with large language models. *Nature* 2025;642:451–457
* Ness RO, et al. MedFuzz: exploring the robustness of large language models in medical question answering. arXiv:2406.06573
* Nori H, et al. Sequential diagnosis with language models. arXiv:2506.22405
* Panickssery A, Bowman SR, Feng S. LLM evaluators recognize and favor their own generations. *NeurIPS* 2024. arXiv:2404.13076
* Qiu P, Wu C, et al. Quantifying the reasoning abilities of LLMs on real-world clinical cases (MedR-Bench). *Nat Commun* 2025. arXiv:2503.04691
* Reese J, Robinson PN, Mungall CJ, et al. Systematic benchmarking demonstrates LLMs have not reached the diagnostic accuracy of traditional rare-disease decision support tools. *Eur J Hum Genet* 2026
* Savage T, et al. Large language model uncertainty proxies: discrimination and calibration for medical diagnosis and treatment. *JAMIA* 2025;32:139–149
* Schmidgall S, et al. AgentClinic: a multimodal agent benchmark to evaluate AI in simulated clinical environments. arXiv:2405.07960
* Singhal K, et al. Toward expert-level medical question answering with large language models (Med-PaLM 2). *Nat Med* 2025
* Verga P, et al. Replacing judges with juries: evaluating LLM generations with a panel of diverse models. arXiv:2404.18796
* Vishwanath K, et al. Medical large language models are easily distracted. arXiv:2504.01201
* Wang et al. LiveClin: a live clinical benchmark without leakage. arXiv:2602.16747†
* White C, et al. LiveBench: a challenging, contamination-limited LLM benchmark. *ICLR* 2025. arXiv:2406.19314
* Yang S, Chiang W-L, et al. Rethinking benchmark and contamination for language models with rephrased samples. arXiv:2311.04850
* Yang et al. (Levy, Goldberg, Wallace). Compared to what? Baselines and metrics for counterfactual prompting. *COLM* 2026. arXiv:2605.01048†
* Zhu Y, et al. DiagnosisArena: benchmarking diagnostic reasoning for large language models. arXiv:2505.14107
