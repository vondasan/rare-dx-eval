# Prior work and how it shaped the design

## Papers cited in the proposal

**Vishwanath et al., "General-purpose large language models outperform specialized clinical AI tools on medical
benchmarks," *Nature Medicine* (2026); preprint arXiv:2512.01191 (Dec 2025).**
* GPT-5.2, Gemini 3.1 Pro and Claude Opus 4.6 (published version; the preprint used GPT-5, Gemini 3 Pro and Claude Sonnet 4.5)
  outperformed OpenEvidence and UpToDate Expert AI in all three evaluations, including a 100-query "Real Clinical
  Queries" benchmark. UpToDate Expert AI refused 19% of queries vs 1–3% for general LLMs.
* **Critique:** the peer-review file and a JMIR commentary argue the design was asymmetric (clinical tools via
  browser, general models via API), and critics asked for retraction.
* → *Our design:* a search-parity arm; identical prompts and a fresh chat for every system; conclusions about
  systems, not "medical training"; system cards documenting access mode.

**Qiu et al., "Quantifying the reasoning abilities of LLMs on clinical cases" (MedR-Bench), *Nature Communications* 16 (2025); arXiv:2503.04691.**
* 1,453 structured cases from PMC case reports published after July 2024 (diagnosis: 957 cases, 491 rare). GPT-4o
  restructured each report into a case summary, reasoning and result, and the ancillary tests were split out as
  ground truth for examination recommendation.
* Diagnosis was evaluated after 1-turn exam recommendation, after free-turn exam recommendation, and with oracle
  (all results) information. Accuracy was > 80% with oracle information but much lower after self-directed exam
  recommendation (e.g. DeepSeek-R1 71.8 / 76.2 / 89.8). Exam-recommendation recall was only ~38–44%, and free-turn
  recommendation gave no reliable gain over 1-turn. Rare-disease diagnosis results were broadly similar to common
  diseases.
* GPT-4o judged diagnosis correctness against the reference with 96% agreement with human reviewers on 100 cases.
  The authors note that they cannot fully exclude training-data leakage.
* → *Our design:* the case source; the FULL condition mirrors their oracle setting and SEL their 1-turn setting; a
  fixed two-finding budget (free-turn added little); the key-hit metric parallels their exam-recommendation recall;
  an LLM-judge tier with human validation.

**Nori et al., "Sequential Diagnosis with Language Models," arXiv:2506.22405 (2025).**
* SDBench turns 304 NEJM-CPC cases into stepwise encounters. A gatekeeper reveals findings only when asked, and
  scoring covers accuracy and cumulative test cost. Off-the-shelf o3 reached 78.6% at $7,850/case. The MAI-DxO
  orchestrator reached 79.9% at $2,397 or 85.5% at $7,184. Physicians reached 20% (on the benchmark's restricted
  protocol).
* → *Our design:* selection is scored separately from final accuracy (key-hit lift); a fixed evidence budget is a
  simple, cost-neutral version of their cost-aware test selection. Limitation: we don't model test costs or
  multi-step questioning.

## Other work consulted
* **RareBench** (Chen et al., arXiv:2402.06341): GPT-4 zero-shot rare-disease differential diagnosis, top-1 ≈ 0.32,
  top-3 ≈ 0.45 on 2,185 patients / 421 diseases. This sets the expectation that top-3 is meaningfully higher than top-1
  and that rare-disease accuracy varies widely by case source.
* **Phenopacket-based LLM benchmarks** (Reese et al. 2024, medRxiv; Eur J Hum Genet 2026): with 5k+ cases, the best
  LLM ranked the correct diagnosis first in ~24% vs 35.5% for Exomiser (phenotype-only). Accuracy depends heavily on
  case presentation. Our MedR-Bench cases include rich work-ups, so expect higher accuracy than phenopacket studies.
* **LLM-as-judge in medicine** (scoping review arXiv:2605.25273; physician-agreement study arXiv:2609.12822): median
  raw judge–expert agreement ~0.83; Cohen's κ 0.59–0.88. No single judge matched physicians on every task, and
  judges disagreed with each other. → a multi-family panel, humans on split votes, an audit sample and per-judge
  agreement reporting.
* **OpenEvidence-specific diagnostic evaluations** are scarce (one AAN 2026 abstract tested a handful of rare-disease
  cases). No quantitative rare-disease benchmark of OE was found, which is the gap this project fills.
* **OpenEvidence access:** official docs describe an API (docs.openevidence.com), but a third-party directory
  (Oct 2026) reports no public self-serve developer API, and access to the newer Darwin model is by research
  application. The web app is free for verified US clinicians/students. → manual collection, with API access worth
  asking about.

## Sources
- Vishwanath et al. preprint: https://arxiv.org/abs/2512.01191 · published supplement: https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs41591-026-04431-5/MediaObjects/41591_2026_4431_MOESM2_ESM.pdf
- Coverage and critique: https://www.techtarget.com/healthtechanalytics/news/366644497/General-purpose-AI-beats-out-specialized-clinical-AI-in-some-assessments · https://www.jmir.org/2026/1/e108066/PDF
- MedR-Bench: https://arxiv.org/abs/2503.04691
- SDBench / MAI-DxO: https://arxiv.org/abs/2506.22405
- RareBench: https://arxiv.org/abs/2402.06341
- Phenopacket GPT-4 study: https://medrxiv.org/content/10.1101/2024.07.22.24310816v1.full
- LLM-judge review: https://arxiv.org/pdf/2605.25273 · https://arxiv.org/pdf/2609.12822
- OpenEvidence API docs: https://docs.openevidence.com · https://providers.apievangelist.com/providers/openevidence/
- AAN 2026 abstract: https://index.mirasmart.com/AAN2026/PDFfiles/AAN2026-000322.html

*Numbers above were taken from abstracts, search summaries and the parts of the papers read. Verify against the full
texts before quoting them in the report.*
