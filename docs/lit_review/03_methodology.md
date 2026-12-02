# Literature review 3: evaluation methodology beyond top-k accuracy (2023–2026)

*Compiled 2026-12-01 by a research subagent (web-verified; [unverified detail] where a number wasn't checked).*

| # | Paper / guideline | Venue | Relevance |
|---|---|---|---|
| 1 | Qiu et al., MedR-Bench | arXiv 2025; Nat Commun 2025 | Our source. GPT-4o judge 96% on 100 checked cases; reasoning efficiency / factuality / completeness |
| 2 | Verga et al., Replacing Judges with Juries (PoLL) | arXiv 2404.18796 | Precedent for our 3-family panel; less bias, 7× cheaper than one GPT-4 judge |
| 3 | Panickssery, Bowman, Feng, LLM evaluators favor own generations | NeurIPS 2024 | Self-preference grows with self-recognition |
| 4 | Arora et al., HealthBench | arXiv 2505.08775 | Physician rubrics, grader ≈ physician agreement; re-analysis: ceiling ~55–75% |
| 5 | Bedi et al., MedHELM | Nat Med 2026 | 3-LLM jury; ICC vs clinicians 0.47 vs clinician–clinician 0.43 |
| 6 | McDuff et al., AMIE DDx | Nature 2025 | Top-1..10 + 5-point DDx quality score [Bond 2012 origin unverified] |
| 7 | Chen et al., RareBench | KDD 2024 | HPO/Orphanet/OMIM, top-k recall, IC-based few-shot |
| 8 | Reese et al. (phenopackets) | Eur J Hum Genet 2026 | LLM top-1 23.6% vs Exomiser 35.5%; Mondo-based automatic grading (Chimirri) |
| 9 | Zhao et al., DeepRare | Nature 2026 | Recall@1/3/10; experts agree with 95.4% of reasoning chains |
| 10 | Savage et al., LLM uncertainty proxies | JAMIA 2025 | Verbalised confidence overconfident; sample consistency best AUROC 0.68–0.79 |
| 11 | Omar et al., confidence of LLMs | JMIR Med Inform 2025 | Confidence discriminates poorly [numbers unverified] |
| 12 | Griot et al., MetaMedQA | Nat Commun 2025 | Models fail to say "I don't know" / NOTA |
| 13 | Johri et al., CRAFT-MD | Nat Med 2025 | Vignette → conversation and MCQ → free response both drop accuracy |
| 14 | Li et al., MediQ | NeurIPS 2024 | Ask-or-commit; abstention +22.3% relative, below full information |
| 15 | Schmidgall et al., AgentClinic | arXiv 2024–25 | Sequential accuracy far below static |
| 16 | Nori et al., SDBench / MAI-DxO | arXiv 2025 | Accuracy–cost Pareto with priced tests |
| 17 | Chen Y. et al., Reasoning models don't always say what they think | arXiv 2505.05410 | CoT mentions used hints < 20% of the time |
| 18 | Miller, Adding Error Bars to Evals | arXiv 2411.00640 | Clustered SEs, paired question-level differences |
| 19 | Gallifant et al., TRIPOD-LLM | Nat Med 2025 | 19-item reporting guideline |
| 20 | Park et al., MI-CLEAR-LLM | Korean J Radiol 2024 (+2025 update) | Minimum reporting items for API models |
| 21 | Huo et al., CHART | BMC Med / JAMA Netw Open 2025 | Chatbot health-advice reporting |

## Methods to add (priority, effort, cost)
1. Clustered paired inference: case-level bootstrap, McNemar/Cochran's Q, mixed logistic (case random intercept), Holm/BH. 1 day, $0.
2. Rank metrics: MRR; top-1 stability and Kendall τ across repeats. Hours, $0.
3. Judge validity: Fleiss κ, judge-vs-human κ/sens/spec vs human–human; **leave-own-family-out** panel. 1–2 days, $0.
4. Ontology partial credit (Orphanet/Mondo; parent/child/subtype/group). 3–4 days, ~$5–10.
5. Calibration: verbalised probabilities + consistency-based confidence from repeats; ECE, Brier, AUROC, risk–coverage. 2–3 days, ~$20–30.
6. Abstention ("need more information") in stem-only / random. 1 day, ~$10.
7. Lite sequential, cost-aware arm (history → exam → labs → imaging → genetics, notional costs). 3–4 days, ~$30–40.
8. 5-point DDx quality score for misses (LLM-rated, human-validated). 1 day, ~$10.
9. Reasoning completeness vs MedR-Bench references; faithfulness via our perturbations. 2 days, ~$10–15.
10. TRIPOD-LLM + MI-CLEAR-LLM checklists. Half a day, $0.
