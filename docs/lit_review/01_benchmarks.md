# Literature review 1: medical LLM benchmarks and headline diagnostic studies (2023–2026)

*Compiled 2026-12-01 by a research subagent from web searches (abstracts/snippets, not full texts). Items marked
[UNCERTAIN] must be checked against the full text before citing.*

| # | Name (first author) | Year / venue | What it tests | Metric | Key finding | Link |
|---|---|---|---|---|---|---|
| 1 | Med-PaLM 2 (Singhal) | Nat Med 2025 (preprint 2023) | MedQA, MedMCQA, PubMedQA, MMLU-clinical + long-form | MCQ accuracy; physician preference | 86.5% MedQA; preferred on 8/9 axes. Typical saturated MCQ benchmark | doi:10.1038/s41591-024-03423-7 |
| 2 | Kanjee, Crowe, Rodman | JAMA 2023 | GPT-4 on 70 NEJM CPC cases | DDx inclusion; quality 0–5 | Top answer correct 39%; mean quality 4.2 | PMC10273128 |
| 3 | Jin et al. "Hidden flaws" | npj Digit Med 2024 | GPT-4V, 207 NEJM Image Challenge | Accuracy; rationale grading | 81.6% vs 77.8% physicians, but 35.5% of correct answers had flawed rationales | arXiv:2401.08396 |
| 4 | RareBench (Chen) | KDD 2024 | Rare-disease phenotype extraction + DDx, 5 subsets | Top-1/3/10 recall | GPT-4 ≈ senior doctors on 75 cases; KG few-shot helps | arXiv:2402.06341 |
| 5 | AgentClinic (Schmidgall) | arXiv 2024/25 | Sequential dialogue diagnosis, injected biases | Accuracy | Sequential format cuts accuracy sharply; biases hurt | arXiv:2405.07960 |
| 6 | Goh et al. RCT | JAMA Netw Open 2024 | 50 physicians ± GPT-4 | Reasoning score | 76% vs 74% (n.s.); GPT-4 alone higher than both | PMC11519755 |
| 7 | CRAFT-MD (Johri) | Nat Med 2025 | Simulated patient conversations, 2,000 vignettes | Accuracy vignette vs conversation | Accuracy falls in conversation; poor history gathering | doi:10.1038/s41591-024-03328-5 |
| 8 | AMIE conversational (Tu) | Nature 2025 | Text OSCE vs PCPs | Top-k; 32+26 rated axes | AMIE better on most axes [UNCERTAIN case count 149/159] | doi:10.1038/s41586-025-08866-7 |
| 9 | AMIE DDx (McDuff) | Nature 2025 | 302 NEJM CPCs, clinicians ± AMIE | Top-1/top-10 | AMIE top-10 59.1% vs clinicians 33.6%; assisted 51.7% | doi:10.1038/s41586-025-08869-4 |
| 10 | Brodeur, Rodman et al. | arXiv 2024; Science 2026 [UNCERTAIN] | o1-preview on 5 reasoning tasks | DDx accuracy, R-IDEA | Beat physicians on DDx/management; not on probabilistic reasoning | arXiv:2412.10849 |
| 11 | MedXpertQA (Zuo) | ICML 2025 | 4,460 hard board questions | MCQ accuracy | Anti-saturation, anti-leak filtering; models still low | arXiv:2501.18362 |
| 12 | MedR-Bench (Qiu) | Nat Commun 2025 | 1,453 post-Jul-2024 PMC cases | Accuracy + reasoning efficiency/factuality/completeness | ~90% of steps factual but critical steps omitted; GPT-4o restructuring may add artefacts | arXiv:2503.04691 |
| 13 | HealthBench (Arora, OpenAI) | arXiv 2025 | 5,000 conversations, 48,562 physician rubric criteria | Rubric score, GPT-4.1 grader | Grader ≈ physician–physician agreement; Hard subset ≤ 32% | arXiv:2505.08775 |
| 14 | MedHELM (Bedi, Shah) | arXiv 2025 [UNCERTAIN venue] | 121 tasks, 35 benchmarks | Win-rate; 3-LLM jury | Jury–clinician ICC 0.47 vs clinician–clinician 0.43 | arXiv:2505.23802 |
| 15 | DiagnosisArena (Zhu) | arXiv 2025; ACL Findings 2026 | 1,113 case reports, 28 specialties | Open-ended vs MCQ | o1 31% open-ended → 62% with MCQ; no pre/post-cutoff gap | arXiv:2505.14107 |
| 16 | SDBench / MAI-DxO (Nori) | arXiv 2025 | 304 NEJM CPCs revealed stepwise, tests cost money | Accuracy vs cost | 80–85% vs ~20% physicians (restricted baseline) [UNCERTAIN exact] | arXiv:2506.22405 |
| 17 | Bedi et al. "Fidelity of medical reasoning" | JAMA Netw Open 2025 | MedQA with correct option → "None of the other answers" | Accuracy drop | All models drop, up to ~38%; CoT doesn't fix (68 items) | doi:10.1001/jamanetworkopen.2025.26021 |
| 18 | RareArena | 2025 dataset [UNCERTAIN venue] | ~50k PMC rare-disease cases | Top-1/5, GPT-4o judge | GPT-4o ~57% top-5 screening | hf: THUMedInfo/RareArena |
| 19 | Reese, Robinson, Mungall (phenopackets) | Eur J Hum Genet 2026 | 5,213 phenopackets, 378 diseases; 7 LLMs vs Exomiser | Top-k rank | Best LLM top-1 23.6% vs Exomiser 35.5% | doi:10.1038/s41431-026-02054-5 |
| 20 | Bean, Mahdi et al. | Nat Med 2026 | RCT, ~1,300 public users with LLMs | Condition / disposition | Models alone 94.9%; users with LLMs < 34.5%; simulated users overestimate | doi:10.1038/s41591-025-04074-y |

**Why knowledge benchmarks saturate:** multiple-choice format (option elimination: rows 15, 17), contamination
(MedCheck audit, arXiv:2508.04325), and exam-style vignettes. Newer work uses open-ended answers, post-cutoff
sourcing, interactive formats, and rubric/jury grading.

## Lessons we can adopt
1. Ranked top-10 differential → top-1/5/10 and MRR (comparable with McDuff, RareBench, Reese).
2. Open-ended vs multiple-choice gap on ~100 cases (DiagnosisArena).
3. "None of the above" arm on counterfactual cases (Bedi 2025): does the model pick the original, now-wrong answer?
4. Split by publication date vs each model's training cutoff.
5. Validate the judge panel like MedHELM/HealthBench (κ, judge-vs-human, human-vs-human, self-preference).
6. Check whether correct rationales cite the decisive finding (Jin 2024; MedR-Bench).
7. Small sequential-diagnosis pilot with a gatekeeper (SDBench, CRAFT-MD, AgentClinic).
8. Confidence → ECE, Brier, accuracy-vs-coverage.
9. Common-disease bias: do errors drift toward more prevalent diseases (Orphanet prevalence)?
10. Paired tests / case random effects; cite Bean 2026, Goh 2024 (static benchmarks ≠ real use) and Reese 2026 (Exomiser baseline).
