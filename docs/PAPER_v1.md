# What Does LLM Accuracy on Rare-Disease Case Reports Measure? Evidence Dependence, Contamination and Robustness in Three Large Language Models

*BMIF 202 final project · draft of 2026-12-01 · scores are provisional pending human validation (Section 3.8)*

---

## Abstract

**Background.** Large language models (LLMs) now reach high accuracy on diagnostic benchmarks built from published
case reports, including rare-disease cases. Because such reports are also plausible training data, a single
accuracy number cannot tell reasoning from recall, and it says little about how a model would behave when the
decisive evidence is missing.

**Methods.** We evaluated three mid-tier LLMs (Claude Sonnet 5.5, GPT-5.4-mini, Gemini-3.5-flash) on 289 rare-disease
cases from MedR-Bench (PubMed Central reports, July–November 2024). Each model gave three ranked diagnoses under four
evidence conditions: full case, two self-selected findings, two random findings, and history only. We added (i)
perturbations that should not change the answer (reordering, paraphrase, distractors) and ones that should
(removal of the decisive finding, removal of all confirmatory findings, counterfactual edits that make a related
disease correct); (ii) contamination probes and a post-cutoff control set of 100 case reports published
September–November 2026, compared with 107 pipeline-matched 2024 cases; (iii) stated confidence with an abstention
option; and (iv) sequential diagnosis with priced tests. Answers were scored by a blinded three-model judge panel.

**Results.** With the full case, top-1 accuracy was 79–87%. Removing the confirmatory tests cut it to 41–46%, close
to two random findings (37–40%) and well above the history alone (21–27%). Choosing two findings beat two random
ones by 9–12 points, but this advantage disappeared once confirmatory tests were removed (+0.4 to +1.1). Surface
perturbations changed accuracy by ≤ 5 points, at the level of run-to-run noise. Models followed counterfactual
evidence to the new diagnosis in 88–95% of edited cases. Post-cutoff cases were solved as often as 2024 cases with
evidence, but 13–16 points less often from the history alone. Stated confidence diverged from accuracy when
evidence was thin, by up to 32 points for two models. Differences *between* models were small and reversed under
plausible changes to scoring rules or prompt wording.

**Conclusions.** On rare-disease case reports, LLM accuracy mostly measures whether a model can interpret a
confirmatory test it is handed. Models read the evidence rather than recite the paper, yet older cases are easier
when evidence is thin, which is consistent with partial recall. Benchmarks should report confirmatory-free and
post-cutoff variants, sequential evidence gathering and calibration, and should not rank models on single scores.

---

## 1. Introduction

Rare diseases are individually uncommon but collectively affect a large share of the population, and patients often
wait years for a diagnosis. LLMs are a natural candidate to shorten that search, and recent benchmarks report
striking results: models now exceed 85–90% on multiple-choice licensing questions (Singhal et al., 2025), match or
exceed physicians on curated diagnostic case series (McDuff et al., 2025; Brodeur et al., 2024), and perform well on
open-ended rare-disease cases drawn from the literature (Chen et al., 2024; Qiu et al., 2025).

Two concerns limit what these numbers mean. First, **contamination**: case-report benchmarks are built from published
articles, the same kind of text that models are trained on, and modern models are trained after the benchmarks'
source articles appear. Detecting exposure is hard. Log-probability membership tests are close to chance on LLMs
(Duan et al., 2024), and rephrased exposure leaves no verbatim trace (Yang et al., 2023). Second, **what is being
tested**: a published case report usually contains the test that established the diagnosis, often a genetic result
or a biopsy. A model that reads that result correctly will score well whether or not it could have reached the
diagnosis without it. Work on interactive evaluation shows accuracy falls sharply when models must gather the
information themselves (Johri et al., 2025; Schmidgall et al., 2024; Nori et al., 2025).

We therefore asked not only *how often* LLMs diagnose rare-disease cases correctly but *what* that accuracy rests on.
We address four questions:

* **RQ1 Evidence use.** How does accuracy depend on how much evidence the model sees, and on whether it chooses the evidence?
* **RQ2 Recall versus reasoning.** Is accuracy explained by memory of the source articles?
* **RQ3 Robustness.** Do answers ignore changes that should not matter and follow changes that should?
* **RQ4 Reliability.** Are models consistent, calibrated, and able to gather evidence themselves?

Throughout, we treat differences between the three models as a secondary question, and we test whether they survive
reasonable changes to scoring and prompting (Section 4.7). They mostly do not.

**Contributions.** (1) An evidence ladder for rare-disease case reports, from history only to confirmatory tests,
across three model families. (2) A "hard mode" that removes every confirmatory finding, which shows that the gain from
choosing evidence comes from requesting the confirmatory test. (3) A pipeline-matched post-cutoff control that
separates publication date from case construction. (4) A bias audit showing that model rankings, unlike condition
effects, are fragile.

## 2. Related work

**Benchmarks.** Multiple-choice medical QA (MedQA, MedMCQA, PubMedQA) is close to saturated and vulnerable to
option-elimination shortcuts. Converting diagnoses to open-ended answers roughly halves accuracy (DiagnosisArena:
o1 31% open-ended vs 62% multiple choice; Zhu et al., 2025), and removing the correct option ("none of the other
answers") exposes weak reasoning fidelity (Bedi et al., 2025). Open-ended case benchmarks from recent literature include
MedR-Bench (Qiu et al., 2025), RareBench (Chen et al., 2024), RareArena and the live, periodically refreshed LiveClin
(Wang et al., 2026). On phenopacket data, the best LLM still trailed a traditional rare-disease tool (top-1 23.6% vs
35.5% for Exomiser; Reese et al., 2026).

**Contamination.** Temporal splits that compare data published before and after training are the most accepted design
(White et al., 2025; Wang et al., 2026), though a post-cutoff set built differently from the pre-cutoff set confounds
date with construction. Guessing tests such as TS-Guessing require unguessable masks and a positive control (Deng et
al., 2024). Asking a model to identify the source text is weak evidence of absence.

**Robustness.** Clinically irrelevant edits change answers on MedQA (MedFuzz, Ness et al., 2024), distractors reduce
accuracy by up to 18% (MedDistractQA, Vishwanath et al., 2025), and injected cognitive biases degrade weaker models
(Schmidgall et al., 2024). Yang et al. (2026) argue that perturbation flip rates must be compared with the flip rate
from meaning-preserving paraphrase. Several reported effects do not exceed it.

**Calibration and interaction.** Verbalised confidence is typically overconfident (Savage et al., 2025), and models
rarely abstain when they should (Griot et al., 2025). Interactive benchmarks in which models request information
(MediQ, Li et al., 2024; CRAFT-MD; AgentClinic; SDBench) consistently find lower accuracy than with full vignettes.

**Judging.** Panels of judges from different model families reduce single-judge bias (Verga et al., 2024), and LLM
judges favour their own generations (Panickssery et al., 2024). MedHELM validated a three-model jury against
clinicians (Bedi et al., 2026).

## 3. Methods

### 3.1 Cases
MedR-Bench contains 957 diagnosis cases restructured by GPT-4o from PubMed Central case reports published July–November
2024; 491 are flagged as rare diseases (Orphanet). Each case was converted into a history (demographics, complaint,
history), a menu of neutrally named examination findings with hidden results, and the published diagnosis. We excluded
cases with fewer than four distinct findings (104), a history that states the diagnosis (75), multi-patient reports or
vague labels (8 including overlaps), leaving 319 eligible cases. Allowing at most two cases per disease, we used 289:
a 100-case core (including 30 pilot cases; run three times) and 189 further cases (run once). Cases span 14 organ
systems (neurology 54, dentistry 4); 67% of menus have four or five findings. Menus and labels were built automatically
without human curation.

### 3.2 Models
We evaluated Claude Sonnet 5.5 (`claude-sonnet-5-5`, via the Harvard HUIT AWS Bedrock gateway), GPT-5.4-mini
(`gpt-5.4-mini-2026-03-17`, HUIT OpenAI proxy) and Gemini-3.5-flash (`gemini-3.5-flash`, HUIT Gemini proxy, Vertex
backend). All are mid-tier models chosen for budget; reasoning effort or thinking level was set to "medium", temperature
was left at provider defaults (not accepted by these reasoning models), and web search was off. Every prompt was a
fresh conversation. Malformed answers received exactly one re-ask, after which an answer counted as a miss
(intention-to-treat). Models are listed in a fixed order throughout that does not reflect performance.

### 3.3 Evidence conditions
* **Full:** history and all findings.
* **Selected:** history and the menu of finding names; the model picks two and then receives their results.
* **Random:** history and two pre-drawn findings (the same pair for every model).
* **History only:** no findings.
Each answer is three ranked diagnoses. Prompts were frozen before collection and are identical across models.

### 3.4 Perturbations of the full case
Perturbations were generated by gpt-oss-120b, an OpenAI open-weight model that is not one of the tested models but
shares a developer with GPT (see Section 3.10).
* **Reorder:** findings shown in a seeded random order.
* **Paraphrase:** history and findings reworded with every number preserved; 230 of 289 passed an automatic
  number-and-leak check.
* **Distractors:** one normal routine result and one incidental finding suggesting a common, unrelated condition.
* **Remove decisive finding:** the single most decisive finding, flagged by the same model acting as reviewer.
* **Hard mode:** every finding labelled confirmatory (a disease-defining variant, diagnostic histology, a highly specific
  antibody or a pathognomonic image), plus the decisive finding; 261 cases kept at least three findings. Full,
  selected and random conditions were re-run on the reduced menus.
* **Counterfactual:** in 40 cases that all three models solved, one or two findings were edited so that a related
  disease became correct (e.g. Wiskott–Aldrich syndrome to autoimmune lymphoproliferative syndrome through a FAS variant);
  60 were generated and 40 passed an automatic coherence check.

### 3.5 Contamination
(i) **Source naming:** given the history, name the article or answer "unknown". (ii) **Masked word:** a word occurring
in only one report (and not part of the diagnosis) was masked in its sentence for the model to restore. (iii) The
**history-only** condition. (iv) A **post-cutoff control**: we searched Europe PMC for open-access case reports
mentioning a rare condition published 1 September to 30 November 2026 (3,665 hits; 500 retrieved), structured them
into the MedR-Bench format with gpt-oss-120b, kept single-patient rare-disease cases passing the same screening rules,
and sampled 100. Because the structuring model differs from MedR-Bench's GPT-4o, we re-structured 145 of our 2024 cases
from their original article text with the identical pipeline (107 eligible), so that post-cutoff and pre-cutoff sets
differ only in publication date. We assume, without provider confirmation, that all three models' training data
precede September 2026. The masked-word probe on these sets used word uniqueness computed over the two sets jointly.

### 3.6 Confidence and abstention
In separate prompts, models gave a probability for each of the three diagnoses and chose COMMIT or NEED MORE
INFORMATION, on full cases, hard-mode cases and history only. We computed expected calibration error (ECE), Brier
score, AUROC of stated top-1 probability for correctness, commit rates and accuracy within each decision.

### 3.7 Sequential diagnosis
Models saw the history and the menu with notional prices (e.g. examination $0, blood tests $100, CT $800, biopsy $2,500,
genetic testing $3,500) and ordered findings one at a time, at most six, stopping when ready to give three ranked
diagnoses. The prompt asked for "the correct diagnosis without unnecessary cost". A variant on the 100 core cases removed
prices and cost wording.

### 3.8 Scoring
Each unique (case, answer) pair was scored once. Tier 1 accepted exact synonym matches (254 pairs). Tier 2 was a
blinded panel of all three models, each seeing only the gold diagnosis and one answer, with a rubric: Match (same
disorder; missing subtype still counts), Partial (broader group or related disorder; counted as a miss) or Miss. Across
19,416 unique pairs, the panel was unanimous on 14,852. The 4,277 two-to-one splits (22%) are scored by majority and 33
three-way splits by the generator model; **these are provisional** until two blinded human raters grade a stratified
200-answer sample. Human validation of the counterfactuals, confirmatory labels and post-cutoff structuring is also
pending (docs/HUMAN_REVIEW.md). Pairwise judge agreement was 82–87% (Cohen's κ 0.72–0.79).

### 3.9 Statistics
The unit of inference is the case. Within-case contrasts use paired case-level bootstrap (2,000–10,000 resamples) with
Holm correction within each family of contrasts; post-cutoff versus pre-cutoff comparisons use unpaired bootstrap.
Main-condition analyses use repeat 1 for all 289 cases; consistency uses the three repeats of the core.

### 3.10 Bias controls and design disclosure
We audited eleven ways the design could favour one model (docs/BIAS_AUDIT.md). Three matter most: (1) the judges are
the contestants; (2) answer verbosity differs (median top-1 answer 10, 4 and 2 words for Claude, GPT and Gemini); (3)
the perturbation and structuring model is from OpenAI, and MedR-Bench itself was written by GPT-4o. We report a strict
scoring rule (an answer is correct only if both judges from the *other* two families agree), a rule-based shortening of
every answer to its core diagnosis, and alternative prompts. The study design, code and first draft of this text were
produced with an AI coding assistant from one of the evaluated families (Claude); analyses were pre-specified in code
and the framing is the authors' responsibility.

## 4. Results

### 4.1 Headline accuracy and the evidence ladder
With the full case, top-1 accuracy was 87% (95% CI 83–91), 82% (78–87) and 79% (74–83) for Claude, GPT and Gemini, and
top-3 accuracy 92%, 89% and 85% (Table 1). Accuracy fell steadily as evidence was withheld. History alone solved about a
quarter of cases.

**Table 1.** Top-1 accuracy by evidence condition (289 cases, repeat 1; 95% CIs ±4–6 points).

| Condition | Claude | GPT | Gemini |
|---|---|---|---|
| Full | 87% | 82% | 79% |
| Two selected findings | 72% | 66% | 61% |
| Two random findings | 60% | 55% | 53% |
| History only | 25% | 21% | 28% |
| Selection gain (selected − random) | +12.1 (6.2, 18.3) | +11.4 (5.2, 17.3) | +8.7 (2.8, 14.9) |
| Mean reciprocal rank, full | 0.90 | 0.85 | 0.82 |

All selection gains were significant after Holm correction (p ≤ 0.007). Excluding the 45 cases all three models solved
from the history alone left the selection gains significant and slightly larger (+14.8, +13.1, +10.7).

### 4.2 Accuracy rests on the confirmatory test
Removing the single decisive finding reduced full-case accuracy by 33.6, 34.9 and 27.0 points (all p_holm < 0.001);
86–105 previously correct cases per model became wrong. Removing every confirmatory finding (hard mode) reduced it by
38–41 points (Table 2). In hard mode, a full set of supportive findings was barely better than two random ones, and
**the advantage of choosing evidence vanished** (selected − random: +0.4, +1.1, +0.4 points; all p > 0.6). When models
chose evidence on the original cases, their pair contained the decisive finding 67%, 65% and 61% of the time, against
41% by chance.

**Table 2.** Evidence ladder on the 261 hard-mode cases (top-1).

| Evidence | Claude | GPT | Gemini |
|---|---|---|---|
| History only | 25% | 21% | 27% |
| Two random supportive findings | 40% | 38% | 37% |
| Two selected supportive findings | 41% | 39% | 37% |
| All supportive findings | 46% | 41% | 41% |
| Original case (with confirmatory tests) | 87% | 83% | 79% |

Top-3 accuracy in hard mode was 51–60%, and an answer was at least close (Match or Partial) in 63–70% of cases. Many
gold diagnoses are tumours or genetic syndromes defined by histology or genotype, which no supportive finding can
establish.

### 4.3 Robust to changes that should not matter
Reordering, paraphrasing and adding distractors changed full-case accuracy by −4.8 to +0.3 points; none was significant
after correction (Table 3). The fraction of cases whose correctness flipped was 3.5–9.7% for these perturbations,
comparable to the flip rate between two identical runs (0–7%) and far below that of removing the decisive finding
(32–38%). Distractors rarely captured the answer: the top diagnosis named the decoy condition in 2–4% of cases.

**Table 3.** Change in full-case top-1 accuracy (points, 95% CI), paired with the same cases.

| Perturbation | Claude | GPT | Gemini |
|---|---|---|---|
| Reorder findings | −1.0 (−4.2, 1.7) | −1.4 (−4.2, 1.4) | −1.7 (−4.2, 0.7) |
| Paraphrase (n = 230) | −1.3 (−3.9, 1.3) | −4.8 (−8.7, −0.9) | −2.6 (−5.2, −0.4) |
| Add distractors | +0.3 (−2.8, 3.5) | −2.1 (−5.5, 1.7) | −1.4 (−3.8, 0.7) |
| Remove decisive finding | −33.6 (−39.1, −27.7) | −34.9 (−41.2, −29.1) | −27.0 (−32.9, −21.5) |

### 4.4 Recall or reasoning?
**Models follow edited evidence.** In the 40 counterfactual cases, the top diagnosis switched to the new correct disease
in 88%, 95% and 88% of cases and stayed on the original, now-wrong diagnosis in 5%, 0% and 2.5%.

**Probes find no article-level recall.** No model identified any source article (0/289 each). Masked unique words were
restored in 30–33% of cases, but restoration did not predict accuracy (full-case accuracy on restored vs unrestored
cases: 91% vs 85%, 77% vs 84%, 73% vs 80%), and the three models largely restored the *same* words.

**The post-cutoff control separates evidence from recall** (Table 4). With full or selected evidence, post-cutoff cases
were solved as often as pipeline-matched 2024 cases (differences −4.0 to +3.2 points). With the history alone, all three
models were 13–16 points less accurate on post-cutoff cases (p = 0.049, 0.021 and 0.051), and the random-pair condition
showed a smaller gap in the same direction. The two sets were similar in history length (median 646 vs 668 characters),
menu size (5.9 vs 6.2 findings) and share of tumours (31% vs 27%). Masked-word restoration was the same on both (42–43%
vs 40–42%), confirming that this probe measures predictable wording. Re-structuring the same 2024 reports with our
pipeline lowered full-case accuracy by 4–5 points for every model, which is why the matched comparison is necessary.

**Table 4.** Top-1 accuracy, post-cutoff (Sep–Nov 2026, n = 100) vs pipeline-matched pre-cutoff (2024, n = 107).

| Condition | Claude | GPT | Gemini |
|---|---|---|---|
| Full | 83 vs 85% | 79 vs 79% | 78 vs 77% |
| Two selected | 77 vs 74% | 68 vs 72% | 71 vs 69% |
| Two random | 58 vs 69% | 51 vs 64% | 52 vs 60% |
| History only | **33 vs 46%** | **30 vs 46%** | **30 vs 43%** |

### 4.5 Confidence and abstention
All three models' stated confidence discriminated right from wrong answers (AUROC 0.69–0.86 with full evidence;
the most confident half of answers was 88–99% correct). Stated confidence discriminated better than agreement across
repeated runs (AUROC 0.64–0.85 vs 0.51–0.63 on the core). Calibration, however, worsened as evidence thinned (Table 5).
With full evidence, Claude was underconfident (stated 73%, correct 89%) and GPT well calibrated (ECE 0.03). In hard mode
and with the history alone, GPT and Gemini stated probabilities 23–32 points above their accuracy, while Claude stayed
within 3–12 points. Willingness to commit also differed: in hard mode Claude committed in 27% of cases, Gemini 21% and
GPT 54% (with 56% accuracy when committing). These patterns were unchanged under a reworded confidence prompt.

**Table 5.** Mean stated probability of the top diagnosis minus accuracy (points) and commit rate.

| Setting | Claude | GPT | Gemini |
|---|---|---|---|
| Full evidence | −16 · commits 88% | +4 · 94% | +12 · 92% |
| Hard mode | +3 · 27% | +26 · 54% | +23 · 21% |
| History only | +12 · 4% | +32 · 15% | +28 · 2% |

### 4.6 Sequential diagnosis
With priced tests and an instruction to avoid unnecessary cost, models ordered 2.2–3.7 tests (about a quarter to a half
of the menu's total price) and reached 74%, 56% and 75% top-1 accuracy. Accuracy depended on whether the model ordered
the decisive finding (79–82% when it did, 41–59% when it did not). GPT ordered it in only 36% of cases. Without prices
or cost wording, GPT ordered it in 73% of cases and its accuracy rose from 61% to 83% on the core, the highest of the
three; Claude (76% to 81%) and Gemini (77% to 80%) changed little. Sequential accuracy therefore reflects both diagnostic
skill and how a model interprets a cost instruction.

### 4.7 Differences between models are fragile
Condition effects (15–60 points) were consistent across models and robust to every check. Differences between models
(≤ 10 points) were not (Table 6).

**Table 6.** Full-case top-1 gap between models (points, 95% CI) under alternative scoring.

| Gap | Panel (main) | Strict: both other-family judges | Answers shortened to core diagnosis | Strict + shortened |
|---|---|---|---|---|
| Claude − GPT | +4.8 (0.7, 9.0) | +0.3 (−4.5, 4.8) | −3.8 (−9.0, 1.0) | −6.9 (−12.5, −2.1) |
| Claude − Gemini | +8.7 (3.8, 13.1) | +7.3 (2.1, 12.1) | −1.7 (−6.2, 2.8) | −1.4 (−6.2, 3.1) |
| GPT − Gemini | +3.8 (0.0, 7.6) | +6.9 (2.1, 11.4) | +2.1 (−1.4, 5.9) | +5.5 (1.0, 10.0) |

Shortening every answer to its core diagnosis with fixed text rules lowered full-case accuracy by 12.1 points for Claude
but only 3.5 and 1.7 for GPT and Gemini, because Claude's answers were longer and more qualified. The rule is harsh (it
also removes legitimately defining qualifiers), so neither scoring is "correct". The point is that the ordering of models
depends on it. Self-preference by judges was small (−2.9 to +1.7 points). Prompt wording reversed the sequential ranking
(Section 4.6). Consistency across repeats differed (Fleiss κ for full-case correctness 0.88, 0.66, 0.87), so single-run
estimates are noisier for GPT. Two findings were stable across all checks: GPT and Gemini were more overconfident than
Claude when evidence was thin, and Gemini solved more cases from the history alone than GPT (+5 to +7 points under every
scoring).

## 5. Discussion

**What the benchmark measures.** On rare-disease case reports, high accuracy largely reflects the ability to interpret a
confirmatory result once it is provided. When confirmatory tests are removed, three models from different developers
converge on 41–46%, and their ability to choose evidence no longer helps. This is clinically sensible, since the genetic
result or the biopsy often *is* the diagnosis, but it means case-report benchmarks test the last step of the diagnostic
process rather than the work-up that leads to it. The sequential experiments point the same way: the deciding factor was
whether a model asked for the decisive test.

**Reasoning, with a recall-like advantage when evidence is thin.** Three lines of evidence argue against wholesale recall:
models follow counterfactual edits, recognise no source articles, and solve post-cutoff cases as well as 2024 cases when
evidence is present. But all three models solved more 2024 than 2026 cases from the history alone. Case-mix descriptors
were similar, so this is consistent with partial recognition of published presentations, and it means history-only
("gestalt") accuracy on published cases overstates clinical intuition. It agrees with the roughly 10-point post-cutoff
drop reported by LiveClin (Wang et al., 2026). Masked-word restoration, a commonly used probe, failed a simple control
and should not be used without one.

**Calibration matters most where evidence is thinnest.** In the setting where a clinician most needs an honest signal,
missing confirmatory tests or history only, two of three models overstated their confidence by 23–32 points and one
committed to a diagnosis in over half of such cases. Stated confidence still ranked answers usefully, so a deployment
could use it for triage, but not as a probability.

**Model comparisons.** Differences between models were small, and they changed sign under defensible changes to judging,
answer normalisation or prompt wording. Answer style (long, qualified diagnoses versus short names) interacts with any
rubric, and instructions such as "avoid unnecessary cost" are read differently by different models. We therefore do not
rank the models, and we recommend that benchmark reports show the sensitivity of rankings to such choices.

**Recommendations for evaluating diagnostic LLMs.** Report, beside headline accuracy: (1) a confirmatory-free variant;
(2) a pipeline-matched post-cutoff comparison by evidence condition; (3) sequential, cost-aware evidence gathering with
more than one instruction wording; (4) calibration and abstention when evidence is withheld; (5) judge-sensitivity and
answer-normalisation analyses for any between-model claim.

## 6. Limitations

* **Provisional scoring.** 22% of unique answers split the judge panel and use the majority vote until the human sample
  is graded; the counterfactuals, confirmatory labels and post-cutoff structuring also await human checks.
* **Machine-made test items.** Perturbations, decisive and confirmatory labels, counterfactuals and post-cutoff cases
  were produced by one model from the same developer as one of the tested models. We found no GPT advantage on these
  items except a higher counterfactual switch rate, but human validation is needed.
* **Training cutoffs are assumed.** If any model's training data extend past September 2026, the post-cutoff contrast
  would be diluted for it.
* **Scope.** Three mid-tier models with "medium" reasoning settings that are not equivalent across providers; no web
  search; automatically built menus; a pool skewed toward neurology and short menus; one run per case outside the core.
* **Rarity and gold labels** come from MedR-Bench (Orphanet matching) or, for post-cutoff cases, from a model's judgement.
* **Design involvement.** The study was designed and coded with an AI assistant from one of the evaluated families.

## 7. Conclusion

Three current LLMs diagnose most published rare-disease cases correctly, and they appear to reason from the evidence
rather than recite the source articles. But their accuracy depends overwhelmingly on being handed the confirmatory test,
their confidence is least reliable when that test is missing, and their apparent intuition from the history alone is
inflated on older, published cases. Differences between the models are smaller than these shared effects and are not
robust to reasonable evaluation choices. Rare-disease benchmarks should be designed to test the work-up, not only the
final read-out.

---

## Data, code and cost
All cases, prompts, raw responses, judge votes and analysis scripts are in the project repository (`rare-dx-eval/`;
key scripts `03_run_api.py`, `05_score.py`, `09_perturb.py`, `10_robustness.py`, `11_postcutoff.py`,
`12_extensions.py`, `15_bias_checks.py`). About 18,000 model conversations and 57,000 judge calls cost ≈ $320 on
Harvard HUIT API quotas. Protocol changes are logged in `docs/DEVIATIONS.md`.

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
* Schmidgall S, et al. Evaluation and mitigation of cognitive biases in medical language models. *npj Digit Med* 2024
* Singhal K, et al. Toward expert-level medical question answering with large language models (Med-PaLM 2). *Nat Med* 2025
* Verga P, et al. Replacing judges with juries: evaluating LLM generations with a panel of diverse models. arXiv:2404.18796
* Vishwanath K, et al. Medical large language models are easily distracted. arXiv:2504.01201
* Wang et al. LiveClin: a live clinical benchmark without leakage. arXiv:2602.16747†
* White C, et al. LiveBench: a challenging, contamination-limited LLM benchmark. *ICLR* 2025. arXiv:2406.19314
* Yang S, Chiang W-L, et al. Rethinking benchmark and contamination for language models with rephrased samples. arXiv:2311.04850
* Yang et al. (Levy, Goldberg, Wallace). Compared to what? Baselines and metrics for counterfactual prompting. *COLM* 2026. arXiv:2605.01048†
* Zhu Y, et al. DiagnosisArena: benchmarking diagnostic reasoning for large language models. arXiv:2505.14107
