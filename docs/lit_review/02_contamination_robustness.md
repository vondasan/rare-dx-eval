# Literature review 2: contamination detection and robustness testing (2023–2026)

*Compiled 2026-12-01 by a research subagent (web-verified titles/venues; [partly verified] where noted).*

| # | Paper | Year / venue | Method | Key finding | Link |
|---|---|---|---|---|---|
| 1 | Deng et al., TS-Guessing | NAACL 2024 | Mask a wrong MC option / unlikely word; positive control = model fine-tuned on test set | GPT-4 restored missing MMLU options 57% | aclanthology.org/2024.naacl-long.482 |
| 2 | Golchin & Surdeanu, "Time Travel in LLMs" | ICLR 2024 | Guided vs general completion | GPT-4 contaminated on AG News, WNLI, XSum | arXiv:2308.08493 |
| 3 | Golchin & Surdeanu, Data Contamination Quiz | TACL 2025 | Pick verbatim original among 3 paraphrases (25% chance), position-bias correction | Black-box; finds more contamination | aclanthology.org/2025.tacl-1.37 |
| 4 | Shi et al., Min-K% Prob (WikiMIA) | ICLR 2024 | Low-probability-token log-prob | +7.4% on WikiMIA | arXiv:2310.16789 |
| 5 | Zhang et al., Min-K%++ | ICLR 2025 | Normalised Min-K% | +6–10 AUROC; needs logprobs | arXiv:2404.02936 |
| 6 | Duan et al., "Do MIAs work on LLMs?" (MIMIR) | COLM 2024 | i.i.d. members/non-members | MIAs ≈ chance; earlier success = distribution shift | arXiv:2402.07841 |
| 7 | Das, Zhang, Tramèr, "Blind baselines beat MIAs" | arXiv 2024 | Model-free classifiers | Beat SOTA MIAs on 8 datasets (temporal shift, not membership) | arXiv:2406.16201 |
| 8 | Yang et al., rephrased samples | arXiv 2023 | Train on rephrased test sets | 13B model hits 85.9 MMLU; n-gram checks miss it | arXiv:2311.04850 |
| 9 | White et al., LiveBench | ICLR 2025 | Monthly-refreshed questions | Template for temporal splits | arXiv:2406.19314 |
| 10 | Wang et al., LiveClin | arXiv 2026 | Recent PMC case reports, pre/post-cutoff | GPT-5 drops ~10 pts post-cutoff [partly verified] | arXiv:2602.16747 |
| 11 | Ness et al., MedFuzz | arXiv 2024 | Attacker LLM edits MedQA items that shouldn't change the answer | High MedQA accuracy is brittle | arXiv:2406.06573 |
| 12 | Bedi et al., Fidelity of medical reasoning | JAMA Netw Open 2025 | Correct option → "None of the other answers" (clinician-checked, 68/100 kept) | Relative drops 8.8–38.2% | doi:10.1001/jamanetworkopen.2025.26021 |
| 13 | Vishwanath et al., MedDistractQA | arXiv 2025 | Non-literal medical terms; third-party medical details | Up to −17.9%; RAG/fine-tuning don't help | arXiv:2504.01201 |
| 14 | Schmidgall et al., BiasMedQA | npj Digit Med 2024 | 7 injected cognitive biases | GPT-4 fairly robust; open models drop | doi:10.1038/s41746-024-01283-6 |
| 15 | Zack et al. | Lancet Digit Health 2024 | Demographic swaps in vignettes | Top-dx ranking changed in 37% | PMID 38123252 |
| 16 | Omiye et al. | npj Digit Med 2023 | Repeated runs on race-based questions | Inconsistent across runs | doi:10.1038/s41746-023-00939-z |
| 17 | Gourabathina et al., MedPerturb | arXiv 2025 | Gender/style/format perturbations, clinician reads | LLMs sensitive to gender/style | arXiv:2506.17163 |
| 18 | Yang, Levy, Goldberg, Wallace, "Compared to What?" | COLM 2026 | Counterfactual flip rate vs paraphrase flip rate | MedQA gender-swap flips 14.9% vs paraphrase 14.1%: indistinguishable | arXiv:2605.01048 |
| 19 | Mirzadeh et al., GSM-Symbolic / NoOp | ICLR 2025 | Irrelevant clauses | Large drops (re-analysis notes a confound) | arXiv:2410.05229 |
| 20 | Pezeshkpour & Hruschka | NAACL Findings 2024 | Option order | 13–85% gap | aclanthology.org/2024.findings-naacl.130 |

## Validity of contamination tests
- **Strong:** temporal (post-cutoff) splits built with the same pipeline; TS-Guessing *with* unguessable masks and a
  positive control; DCQ (has a 25% chance level).
- **Weak:** log-prob MIAs (≈ chance under i.i.d. splits; APIs don't expose logprobs); guided completion without a
  general baseline; asking for the source article (0/289 is weak evidence: rephrased exposure leaves no verbatim trace).
- **Our probes:** the masked-word probe lacks a non-member and a guessability baseline. Counterfactual switching
  needs a paraphrase baseline (Yang 2026) and human validation (MedFuzz, Bedi).

## Recommendations
1. Post-cutoff control set (60–100 PMC rare-disease reports after all three cutoffs, same structuring pipeline). Highest value.
2. Run the masked-word probe on that set and on paraphrased cases; mask only non-inferable tokens.
3. DCQ on ~100 cases per model.
4. Report the paraphrase-baseline flip rate next to every perturbation; per-case McNemar/mixed models.
5. Human validation of ~40 counterfactuals and ~40 removal cases (κ).
6. Literature-grounded distractors (MedDistractQA types; BiasMedQA-style anchoring/self-diagnosis cues).
7. "Insufficient information" option after removing the decisive finding (open-ended analogue of NOTA).
8. Repeat-run noise floor (we have 3 repeats on the core).
9. Frame history-only (~25%) as a shortcut ceiling, not contamination, unless a post-cutoff contrast says otherwise.
10. Limitations: cite Duan 2024 / Das 2024 for not running MIAs; Yang 2023 for why 0/289 doesn't rule out exposure.
