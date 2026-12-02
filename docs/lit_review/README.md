# Literature review: synthesis (2026-12-01)

Three focused reviews (verified by web search; check [UNCERTAIN] items against full texts before citing):
`01_benchmarks.md` (benchmarks and landmark diagnostic studies), `02_contamination_robustness.md`,
`03_methodology.md` (judging, metrics, calibration, interactive evaluation, statistics, reporting).

## Where our study sits
* Open-ended diagnosis on post-2024 case reports (MedR-Bench, DiagnosisArena, RareArena, LiveClin), not saturated MCQ.
* Our robustness design matches MedFuzz / MedDistractQA / Bedi 2025 (NOTA) in spirit; our hard-mode and
  decisive-removal arms are an open-ended analogue of the "remove the answer cue" tests.
* Our 3-family judge panel follows PoLL (Verga 2024) and MedHELM's jury; self-preference checks follow Panickssery 2024.

## Done after the review
Paraphrase-baseline flip rates (Yang 2026), MRR, strict leave-own-family-out judging, hard mode (all confirmatory
findings removed). See `docs/ROBUSTNESS_RESULTS.md`.

## Recommended next (ranked by value ÷ effort, ~2 weeks, ≤ $100)
1. **Post-cutoff control set** (60–100 PMC rare-disease reports after all three training cutoffs, same pipeline):
   the only strong contamination design (LiveBench, LiveClin, WikiMIA). Also gives a control for the masked-word
   probe and the history-only rate.
2. **Human validation** of the 200-answer judge sample, 40 counterfactuals and ~40 confirmatory/decisive labels (κ).
3. **Confidence + abstention arm**: verbalised probabilities and an "insufficient information" option, especially
   in hard mode and history-only; ECE, Brier, risk–coverage; consistency-based confidence from the repeats
   (Savage 2025, Griot 2025, MediQ).
4. **Lite sequential diagnosis with test costs** on ~100 cases (SDBench, CRAFT-MD, AgentClinic): does the model
   ask for the confirmatory test, and at what cost?
5. **Ontology partial credit** (Orphanet/Mondo) and common-disease-bias analysis of errors (Reese/Chimirri, DiagnosisArena).
6. **Targeted distractors** (MedDistractQA non-literal terms, third-party history; BiasMedQA anchoring cues).
7. **Statistics/reporting**: mixed-effects logistic with case random intercept; TRIPOD-LLM + MI-CLEAR-LLM checklist.
