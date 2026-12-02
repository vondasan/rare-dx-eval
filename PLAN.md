# Study plan and execution strategy

**Does clinical specialization improve rare-disease diagnosis? Evidence selection vs interpretation in medical AI**
BMIF 202 final project, Proposal 1. Plan version 1.0, 2026-11-24. Final report due 2026-12-18.

This document is the single plan of record. The pre-specified statistics are in
[`docs/ANALYSIS_PLAN.md`](docs/ANALYSIS_PLAN.md), the hands-on procedures are in `docs/*_SOP.md`, and
every change after freezing goes in [`docs/DEVIATIONS.md`](docs/DEVIATIONS.md).

---

## 0. Where things stand (as of 2026-11-24)

| Item | Status |
|---|---|
| Proposal 1 and progress-update draft | Done (the progress update still has placeholders) |
| Original pipeline (`week1/`: `cases_v1.json`, `run_api.py`, `analyze.py`, …) | **Lost.** Not on this machine. **Rebuilt from scratch in this repo** |
| 30 pilot cases | **Recovered** from `openevidence_pilot.csv`. All 30 matched to their MedR-Bench PMC IDs (stem similarity > 0.9). All 90 pilot prompts regenerate **byte-identical** |
| Other 70 cases | Re-drawn with the stated rules (seed 42, ≤ 2 per disease, about 8 per organ system). They are a *draft* awaiting curation. They will not match the lost `cases_v1.json`; if a teammate still has that file, reconcile before freezing |
| API pilot (270 responses) | **Not run.** Needs exact GPT and Gemini model IDs plus API keys |
| OpenEvidence | **No verified account.** This is the critical-path dependency (§7) |
| Tests | 61 passing, all offline (no network, no keys) |

---

## 1. Question, aims and hypotheses

**Central question.** Does a domain-specialized clinical AI system (OpenEvidence, OE) diagnose rare diseases more accurately than frontier general-purpose models (GPT, Gemini, Claude)? If it does, does the advantage come from **choosing better evidence**, from **interpreting evidence better**, or from both?

**Why it matters.** Vishwanath et al. (*Nat Med* 2026) found that general-purpose LLMs (GPT-5.2, Gemini 3.1 Pro, Claude Opus 4.6) beat OE and UpToDate Expert AI on broad medical benchmarks. The study was criticised for an *asymmetric interface*: clinical tools ran through browsers with retrieval, while general models ran through APIs. Rare diseases with limited information are where retrieval of specialized literature is most plausibly useful. That is the niche where the Vishwanath result might not hold.

| ID | Hypothesis (direction pre-specified) | Estimand |
|---|---|---|
| H1 | Interpretation: with complete evidence, OE ≠ each general model in top-1 accuracy | Δ top-1, FULL |
| H2 | Selection is informative: for each system, choosing 2 findings beats 2 random findings | SEL − RAND |
| H3 | Specialization helps selection: OE's selection gain is larger than each general model's | (SEL−RAND)_OE − (SEL−RAND)_g |
| S1 (secondary) | Search parity: OE's edge, if any, shrinks when the general models also get web search | OE − g_search |
| S2 (secondary) | Selection quality without interpretation: chosen pairs contain the decisive finding more often than chance | key-hit rate − random expectation |

**How the conditions decompose performance**

```
FULL  = interpretation with nothing hidden                  (ceiling)
RAND  = interpretation of uninformed evidence                (baseline)
SEL   = selection + interpretation
SEL − RAND  = value added by choosing         -> "selection gain"
FULL − SEL  = information shortfall from seeing only 2 findings
key-hit lift = selection quality measured *without* interpretation (S2)
```

The SEL − RAND contrast follows the proposal. It still mixes selection with interpretation, because a system that interprets well gains more from a good pair. Two additions separate the two more cleanly:
1. **Key-hit lift (S2).** Did the chosen pair contain a curated decisive finding, compared with the analytic chance rate `1 − C(n−k,2)/C(n,2)`? This needs no diagnosis at all.
2. **Optional cross-selection arm (XSEL).** Give each API model the pairs that *another* system selected. This yields a selector × interpreter 2×2 design. If GPT diagnoses better from OE's pairs than from its own, OE selects better, independent of interpretation. It is cheap because it is API-only once OE's SEL data exist. Recommended as the first optional add-on (§6, Phase 3 gate).

---

## 2. Design (what changed from the proposal, and why)

| Element | Proposal | This plan | Basis |
|---|---|---|---|
| Cases | ~100 MedR-Bench rare-disease cases | 100 + 5 spares; 30 pilot cases pinned verbatim | Qiu et al. 2025 (MedR-Bench: 957 diagnosis cases, 491 rare) |
| Systems | OE, Gemini, GPT, Claude (Grok optional) | Same. **Drop Grok** (it does not answer the question; it costs time) | — |
| Conditions | FULL, SEL (2 model-chosen), RAND (2 random) | Same, plus a **search-parity arm** (GPT + Gemini, search ON, FULL + SEL, 1 repeat; Claude excluded because Claude on Bedrock has no web search) | Vishwanath et al. 2026 and its published critique |
| Repeats | 3 | 3 (OE falls back to 2 if under 80% done by Dec 9) | — |
| Output | 3 ranked dx | Same, strict format, **one** re-ask, then intention-to-treat | Nori et al. 2025; MedR-Bench |
| Scoring | Synonym normalization + manual review of ambiguous answers | **Three tiers:** exact synonym → blinded 3-family LLM panel → blinded double human review (all split votes + 15% audit), Cohen's κ | MedR-Bench GPT-4o judge 96% agreement; LLM-judge κ 0.59–0.88 in the literature |
| Selection metric | SEL − RAND | Plus key-hit lift (S2) and optional XSEL | Qiu (exam-recommendation recall), Nori (test selection) |
| Leakage controls | Post-Jul-2024 cases | Plus **source-retrieval detection** from citations, a **contamination probe**, and leakage screening of stems | §8 |
| Inference | Bootstrap CIs over cases | Paired case-level bootstrap (10,000), Holm across the primary family, pre-registered sensitivity analyses | §5 |

### 2.1 The case set
* **Source:** `diagnosis_957_cases_with_rare_disease_491.json` (MedR-Bench). These are PMC open-access case reports received Jul–Nov 2024, structured by GPT-4o into a stem, a physical exam, ancillary tests and a gold diagnosis. "Rare" means MedR-Bench's Orphanet match (`checked_rare_disease` non-empty).
* **Screening** (automatic, logged in `data/curation/screening_log.csv`): multi-patient reports, unparseable summaries, the answer in the stem ("hard" leak = a disease phrase; abbreviation-only hits go to the curator), "diagnosed with" in the stem, a menu of fewer than 4 items, and vague or uncertain labels. **Current draft: 491 rare → 323 eligible.**
* **Stratified sample:** the primary organ system is the first `body_category`. The equal quota is ⌊100/14⌋ = 7 per system. Small systems (ENT and Mouth/Teeth have only 4 eligible each) give their slack to the others in a seeded round-robin. At most 2 cases per disease.
* **Evidence menu:** physical exam plus ancillary findings, grouped into **neutral categories** from a fixed 30-label taxonomy (e.g. "Enzyme / metabolic assay", never "reduced glucocerebrosidase"). Each item is flagged `oracle` (its result text names the diagnosis), `diagnostic_statement` ("confirmed", "consistent with") and `key` (curated decisive finding).
* **Curation** (people; [`docs/CASE_CURATION_SOP.md`](docs/CASE_CURATION_SOP.md)): verify the gold label, add synonyms, set `gold_is_rare`, relabel "Other investigations", mark 1–3 key findings, drop leaky cases (spares fill in). Then **freeze** (`cases_v1.json` + sha256). Prompts are frozen afterwards with a sha256 per prompt.

### 2.2 Systems
| System | Access | Search | Decoding | Notes |
|---|---|---|---|---|
| OpenEvidence | Web app, by hand, new chat per prompt | Always on | n/a | Unversioned; record the date/time of each response |
| GPT | HMS IT **Azure OpenAI** (v1 Responses API) | Off (Azure `web_search` in the search arm) | `reasoning.effort` pinned | **Azure deployment name still REPLACE_ME** |
| Gemini | Google Gen AI SDK | Off (Google Search grounding in the search arm) | default | **Exact model ID still REPLACE_ME** |
| Claude | **HUIT API Portal → AWS Bedrock** gateway; **Claude Sonnet 5.5** (`us.anthropic.claude-sonnet-5-5`; chosen for budget, verified live 2026-11-24) | Off; **no search arm** (Bedrock has no server-side tools) | `effort: medium` pinned (Sonnet 5.5 default is high); thinking cannot be disabled; temperature not accepted | No refusal fallbacks (not offered on Bedrock; would change the model) |

Temperature is not comparable across reasoning models, and several APIs no longer accept it. Each provider's default sampling is therefore used and documented, and the 3 repeats measure the stochasticity that results.

### 2.3 Protocol per prompt (identical for API and manual collection)
1. A fresh conversation.
2. FULL/RAND: turn 1 → parse 3 ranked dx. If malformed, **one** re-ask in the same chat.
3. SEL: turn 1 → parse 2 letters (one re-ask if invalid) → turn 2 reveals exactly those 2 results → parse 3 dx (one re-ask).
4. Still failing → recorded as `parse_ok=False` and scored as a miss (intention-to-treat). Reported in the process table.
5. API/network errors are **not** results. They are logged and retried; the run resumes where it stopped.

### 2.4 Volume and cost
| Arm | Conversations | Notes |
|---|---|---|
| Main, 3 API systems | 3 × 100 × 3 × 3 = **2,700** (SEL = 2 turns) | The 270-conversation pilot is a subset and is reused |
| Main, OpenEvidence | 100 × 3 × 3 = **900** by hand (≈ 30–35 person-hours) | Falls back to 2 repeats (600) at the Dec 9 checkpoint |
| Search parity | 2 × 100 × 2 × 1 = **400** (GPT, Gemini) | Search tool fees on top of tokens |
| Contamination probe | 3 × 100 = 300 | Short |
| LLM judge panel | ≈ 3 × (unique non-exact pairs, ~1.5–2.5k) | Low effort, short outputs |

**API budget (limited; HUIT app cap $300/month, ≈ $139.80 left on 2026-11-24).** Measured on a live 15-conversation
Sonnet 5.5 test: ≈ $0.004 per conversation (FULL ≈ $0.002, SEL ≈ $0.008, RAND ≈ $0.002).

| Claude item | Conversations | Projected cost |
|---|---|---|
| Pilot (30 × 3 × 1) | 90 | ≈ $0.35 |
| Main arm (100 × 3 × 3, includes the pilot) | 900 | ≈ $3.50 |
| Contamination probe | 100 | ≈ $0.30 |
| Claude's share of the judge panel (~2,000 pairs, low effort) | ~2,000 short calls | ≈ $2–3 |
| **Total Claude** | | **≈ $7 (about 5% of the remaining quota)** |

Guards in code: every real run prints a projection, checks the live HUIT quota, refuses to start if the run would leave
less than `budget.min_remaining_usd` ($20), asks for confirmation above $1, and stops resumably at `budget.per_run_usd`
($10). Each record logs `est_cost_usd`. GPT (Azure) and Gemini costs depend on those accounts; add their prices to
`config/study.toml` once known.

---

## 3. Execution strategy (phases, owners, gates)

The roles follow the proposal: **Case prep (C)**, **Evaluation (E)**, **Analysis (A)**.

| Phase | Dates | Work | Owner | Exit gate |
|---|---|---|---|---|
| **P0 Setup + API pilot** | Nov 24–26 | Fill the GPT/Gemini model IDs; set keys; `make test`; run 1 real job per system (`--limit 1`) to check SDK parameters; run the API pilot (30 cases × 3 conditions × 1 repeat × 3 systems = 270); score the pilot; fill the progress-update tables | E, A | 270/270 records; under 5% unparseable; cost per conversation measured |
| **P1 Curation + freeze** | Nov 25–29 | Curate 100 + 5 cases (≈ 5–8 min each, 2 curators, 20% double-curated for agreement); review the 4 leak-flagged pilot cases; `freeze`; `02_build_prompts` | C | `cases_v1.json` + sha256 committed; pilot prompt check 90/90 |
| **P2 Main API collection** | Nov 30–Dec 4 | Remaining 70 cases + repeats 2–3 for 3 systems; search arm; contamination probe | E | 2,700 + 600 + 300 records; error log empty |
| **P2′ OpenEvidence** | as soon as access exists → Dec 11 | Pilot sheet (90) → repeat 1 for all 100 → repeats 2–3; randomized order; collectors balanced across conditions | E (+ clinician/MD-student collaborator) | **Dec 2 gate:** no account → reduced plan (§7.1). **Dec 9 gate:** under 80% → 2 repeats |
| **P3 Scoring** | Dec 3–12 (rolling) | `collect` → `judge` → `sheets` → 2 blinded raters → `import` → adjudicate; judge–human agreement check | A (+2 raters) | 0 pending pairs; κ reported; judge agreement ≥ 0.90, otherwise all judged pairs go to humans |
| **P3′ Optional arms** | Dec 5–10, only if P2 is done and OE SEL data exist | XSEL (API models interpret OE's and each other's selections); KEY oracle arm | E | Run only if P2 finished by Dec 5 and the budget allows |
| **P4 Analysis** | Dec 12–15 | `06_analyze.py`: primary + search + sensitivity; review of about 20 disagreement cases (selection failure vs interpretation failure) | A | All tables regenerate from committed data |
| **P5 Report** | Dec 15–18 | Methods (from this plan + DEVIATIONS), results, limitations | All | Submitted Dec 18 |

**Critical path:** OE account → OE collection (30+ person-hours) → OE scoring → H1/H3. Everything else can finish without OE. Write the report so the three-model results stand on their own.

---

## 4. Tests and validation

### 4.1 Software tests (`pytest`, 61 tests, about 0.5 s, run in CI on every push)
| Area | What is tested | File |
|---|---|---|
| Parsing MedR-Bench | bold/plain/nested/paragraph formats, continuation lines, multi-case detection | `test_medr_menu.py` |
| Menu construction | specific-before-generic categorisation, neutral labels only, merging, display order, oracle flagging, Orphanet tag filtering, whole-word leak detection | `test_medr_menu.py` |
| Prompts | SEL never reveals results; RAND reveals exactly the pair; turn 2 reveals only the chosen pair; random pairs are deterministic and independent of order; chance formula | `test_prompts_parse.py` |
| Response parsing | numbered lists with markdown, citations, rationale suffixes, OE-style prose with a reference list; choice parsing incl. invalid/duplicate/out-of-range letters | `test_prompts_parse.py` |
| Runner | design coverage and unique IDs; every condition; pinned pilot pairs; **resume without duplicates**; **crash-truncated line recovery**; API errors retried and not recorded; one re-ask only; invalid selection recorded as a failure | `test_runner.py` |
| Scoring | exact/abbreviation synonyms never auto-match broader terms; judge prompt is blinded (no system/condition names); verdict parsing; majority logic; verdict precedence; review selection (all split votes + audit fraction); source-retrieval detection by PMC ID and by title | `test_scoring.py` |
| Statistics | case means over repeats; paired bootstrap is narrower than unpaired and drops incomplete cases; diff-in-diff; Holm; exact McNemar; Cohen's κ (known value 0.4); Fleiss κ; key-hit lift; power monotonicity | `test_stats.py` |
| Data integrity | **pilot prompts regenerate byte-identical**; 30 pilot cases map to 30 unique PMC IDs with similarity > 0.9; stratified sampling respects quota, disease cap, pins and determinism; ID assignment keeps pilot IDs; OE sheet round-trip; Anthropic/OpenAI request building (blocked domains, no temperature, no fallbacks) and citation extraction; placeholder model IDs refuse to run | `test_cases_oe_clients.py` |
| End-to-end | mock systems → records → scoring → tables → contrasts (a stronger mock system is recovered as better, with a CI excluding 0) | `test_e2e.py` |

`make smoke` runs the whole pipeline (2,700 mock conversations → scoring → tables and figures) offline in about 4 s.

### 4.2 Study-validity checks (run during the study, not unit tests)
| Check | When | Pass criterion / action |
|---|---|---|
| 1-job live dry run per provider | P0 | Parameters accepted; `model_returned` logged; refusals = 0 |
| Pilot format compliance | P0 | Under 5% unparseable after the re-ask; otherwise adjust only the re-ask wording (log a deviation) |
| Curator agreement on key findings | P1 | κ ≥ 0.6 on the 20% double-curated subset; otherwise refine the SOP and re-curate |
| Leak re-screen of frozen stems | P1 | 0 hard leaks among non-pilot cases |
| Judge vs human agreement | P3 | ≥ 0.90 (MedR-Bench reported 0.96); per-judge agreement reported to expose self-preference |
| Human–human κ | P3 | Reported; target ≥ 0.7; disagreements adjudicated |
| Source retrieval (OE + search arm) | P3 | Rate reported; primary contrasts re-run excluding flagged responses |
| Contamination probe | P2 | Flagged cases excluded in a sensitivity analysis |
| Reproducibility | P4 | Fresh clone + committed results → identical tables |

---

## 5. Analysis (summary; full detail in `docs/ANALYSIS_PLAN.md`)
* **Unit of inference = case.** Repeats are averaged within a case (they are not independent).
* **Primary metrics:** top-1 accuracy (Match only); top-3 accuracy is a key secondary metric.
* **CIs:** paired percentile bootstrap over cases, 10,000 resamples, the same indices for every system and condition.
* **Multiplicity:** Holm across the primary family {H1 × 3, H2 × 4, H3 × 3}.
* **Secondary:** search-parity contrasts, key-hit lift, repeat consistency (identical top-1 across repeats; Fleiss κ of correctness), process metrics (re-asks, unparseable, refusals, valid selections, source retrieval).
* **Sensitivity (pre-specified):** Partial counted as a match; excluding source-retrieved responses; repeat 1 only; non-pilot cases only; excluding contamination-flagged cases; principal gold entity rare (`gold_is_rare`); McNemar on majority vote over repeats.
* **Disagreement review:** about 20 cases where OE and the best general model disagree. Each is classified as a *selection failure* (chosen pair lacked the key finding), an *interpretation failure* (key finding present but wrong dx), a *label problem* or a *format problem*.

### Power (simulated, `scripts/08_power.py`)
Assumptions: baseline top-1 55%, between-system case correlation 0.6, case-difficulty SD 1.5 on the probit scale, 3 repeats.

| Cases | +5 pts | +10 pts | +15 pts | +20 pts |
|---|---|---|---|---|
| 30 (pilot) | 0.15 | 0.34 | 0.58 | 0.80 |
| 100 | 0.17 | 0.60 | 0.95 | 1.00 |

**Implication:** with 100 cases the study detects differences of about **13–15 points** reliably. A 10-point difference is a coin flip, and the interaction H3 needs roughly **20+ points**. Report estimates with CIs and avoid "no difference" language. The 30-case pilot shows direction only (±18-point CIs, as the progress update already says).

---

## 6. Optional extensions (in priority order; only past the Phase-3 gate)
1. **XSEL cross-selection:** described in §1. It is the best value for money because it isolates selection from interpretation.
2. **KEY oracle arm:** stem + the 2 curated key findings. This gives the interpretation ceiling with 2 findings and calibrates how much of FULL − SEL is a selection loss.
3. **OE with more repeats** if access is generous (narrower OE CIs).
4. ~~Grok~~: dropped. It adds a fourth general model and does not test specialization.

---

## 7. Dependency bottlenecks

| # | Bottleneck | Type | Impact if it fails | Mitigation / fallback | Decision date |
|---|---|---|---|---|---|
| D1 | **Verified OpenEvidence account** (free only to verified US clinicians/med students; unverified accounts get a few questions a day) | External, critical path | No H1/H3 | Recruit an MD-student/clinician collaborator; ask the course staff and HMS contacts; check OE research/API access (docs.openevidence.com lists an API; a third-party directory says there is no public self-serve API; Darwin research access is by application) | **Dec 2** |
| D2 | **OE manual labour** (900 prompts ≈ 30–35 h; SEL needs 2 turns) | People | Incomplete repeats | Split across 3–4 collectors; randomized, balanced order; Dec 9 checkpoint → 2 repeats; **never automate the web UI** (terms of service) | Dec 9 |
| D3 | **Access routes + keys.** GPT: HMS IT Azure OpenAI. HMS IT lists eligibility as Quad-based faculty/staff with Level-4 projects, so student access must be confirmed (hms-it-ai@hms.harvard.edu); needs a resource endpoint, a key and a deployment name. Claude: HUIT API Portal Bedrock app; needs a **HUIT billing number tied to a PI's 33-digit budget code** (students need a sponsor) and confirmation of which Opus versions the gateway offers. Gemini: key and model ID | Admin | Pilot blocked | `scripts/00_check_api.py` verifies key, endpoint, model/deployment and multi-turn; fallback for GPT = Harvard API Portal "OpenAI Direct API" (billing ID) or Bedrock-hosted GPT | Nov 25 |
| D4 | **Human curation** of 100 menus (key findings, synonyms, labels) | People | Freeze slips → all non-pilot runs slip | Pilot runs need no new curation; start curation in parallel with the pilot; 2 curators | Nov 29 |
| D5 | **Two blinded raters** for scoring (ideally clinically trained) | People | No κ; weaker scoring | LLM panel shrinks the human load to split votes + 15% audit (≈ 300–500 pairs) | Dec 6 |
| D6 | **SDK/API drift** (OpenAI/Gemini parameter names unverified offline; Claude Opus 5.5 rejects temperature and disabled thinking) | Technical | Run errors | 1-job dry run per provider; errors are logged and retried, not recorded | P0 |
| D7 | **Model/version drift**, especially OE (silent updates over a multi-week collection) | Technical / validity | Time confound | Randomized order interleaves conditions over time; timestamps logged; collect each repeat in as short a window as possible; report collection dates | ongoing |
| D8 | **Rate limits / outages** | Technical | Delays | Resumable runner with backoff; run providers in parallel terminals | P2 |
| D9 | **Lost legacy code / original 70 cases** | Reproducibility | Non-pilot cases differ from the progress update | Rebuilt; 30 pilot cases verified identical; document in DEVIATIONS; if a teammate has `cases_v1.json`, adopt it | Nov 26 |
| D10 | **MedR-Bench licence / redistribution** | Legal | Cannot publish the raw JSON on GitHub | `data/raw/` is git-ignored; README gives download instructions; publish only derived, curated case files after checking the licence | before first push |
| D11 | **Thanksgiving (Nov 26–29)** | Calendar | Lost days | Front-load the API pilot to Nov 24–25; curation is asynchronous | — |

### 7.1 Fallback ladder for OpenEvidence
| Level | Trigger | OE scope | What can still be claimed |
|---|---|---|---|
| A (plan) | Account by Dec 2 | 100 × 3 × 3 | Everything |
| B | Account late / slow | 100 × 3 × 2 (Dec 9 rule) | Everything, wider OE CIs |
| C | Rate-limited free tier only | 30 pilot cases × 3 × 1 | Descriptive OE results; H1/H3 underpowered |
| D | No access | none | Three general models: selection vs interpretation, effect of search (S1 reframed as "does retrieval help?"), consistency. Still a complete study |

---

## 8. Shortcomings and threats to validity (and what we do about each)

| # | Threat | Why it matters | Mitigation in this plan | Residual (report as a limitation) |
|---|---|---|---|---|
| T1 | **"Specialization" is confounded** with retrieval, UI, hidden system prompts and an undisclosed base model (OE may run frontier general models underneath) | A difference reflects *systems*, not medical training | Search-parity arm; identical prompts; conclusions framed about the evaluated systems (as the proposal already states) | Cannot isolate training effects |
| T2 | **Interface asymmetry** (the Vishwanath critique) | Browser + retrieval vs bare API | Search arm for GPT and Gemini (Claude on Bedrock cannot search); fresh chat per prompt for everyone | OE's UI and system prompt differ by construction |
| T3 | **Source-article retrieval**: OE searches the same literature that contains these exact PMC case reports | A correct answer might come from finding the case, not from reasoning | Collect OE citations; flag responses citing the PMC ID or the article title; no search arm can block domains (Azure and Gemini offer allow-lists only); sensitivity analysis excluding flagged responses | GPT/Gemini search cannot block domains; title matching may miss paraphrased citations |
| T4 | **Training-data contamination**: cases are Jul–Nov 2024, and 2026 models' training cutoffs are later. **The proposal's "post-July 2024" safeguard no longer holds.** MedR-Bench itself has been public since Mar 2025 | Memorization inflates accuracy, possibly unequally | Contamination probe (asks each model to name the source article); sensitivity analysis excluding flagged cases; report it plainly | Probe has low sensitivity (memorization without recall of the title) |
| T5 | **Oracle findings**: about 50% of draft menus contain biopsy/histopathology and about 30% genetic testing. 43% have an item whose text names the diagnosis | SEL can turn into "find the biopsy"; RAND sometimes hits it by chance | Flag `oracle`/`key`; report key-hit lift; stratify the selection gain by oracle presence; keep realistic result texts (a pathology report naming the disease *is* the real result) | The selection task is easier than real practice, where tests cost time and money (Nori et al.) |
| T6 | **Small menus**: 67% of draft menus have 4–5 items (only 6–10 possible pairs) | Compresses SEL − RAND and SEL vs FULL | Curators split merged categories where the source supports it (target ≥ 5 items); report results by menu size | Fixed by the source data |
| T7 | **Gold-label quality**: GPT-4o-extracted, often compound ("X secondary to Y"); the Orphanet flag can be triggered by a *secondary* entity (e.g. lingual TB, deep neck cellulitis) | Mis-scoring; "rare" may be overstated | Curator verifies the label, adds synonyms, sets `gold_is_rare`; rubric scores the principal entity; sensitivity on rare-gold cases | Some ambiguity remains |
| T8 | **Leaky pilot cases**: 4 pinned pilot cases are flagged (RD-011 answer in stem; RD-019, RD-081, RD-086 "diagnosed with" in stem) | Inflated accuracy on those cases | Curator review; if confirmed, keep the pilot data but replace them with spares in the primary analysis (deviation logged) | — |
| T9 | **Case-report bias**: published cases are atypical, teaching-oriented and fully worked up | Accuracy does not transfer to clinical prevalence | State it; this is a comparative, not absolute, evaluation | Inherent |
| T10 | **Scoring bias**: LLM judges are also contestants (self-preference); "Partial" is subjective; rare-disease synonyms are many | Biased accuracy | Blinded single-candidate judging; 3-family majority; humans on all split votes + 15% audit; per-judge agreement; Partial-as-Match sensitivity | — |
| T11 | **Power**: MDE ≈ 13–15 pts; the interaction (H3) is underpowered | False "no difference" readings | Report CIs, avoid null claims, pre-registered family + Holm | — |
| T12 | **Collector effects** for OE (copying errors, choosing between conflicting answers) | Measurement error | Paste the raw response verbatim; dx parsed automatically; a second person verifies 10%; collector ID logged | — |
| T13 | **The two-finding cap is artificial** compared with free-turn sequential diagnosis (Nori SDBench) | External validity of "selection" | Matches MedR-Bench's 1-turn setting (free-turn added nothing there); stated as a design choice | — |
| T14 | **MedR-Bench restructuring errors** (GPT-4o rewrote each case) | Noisy stems/findings | Curator spot-checks against `raw_case` | — |

---

## 9. Deliverables
1. The GitHub repo (this folder): code, tests, frozen cases, prompts, curated results, CI.
2. `results/out/`: accuracy tables (md/csv), primary/search/sensitivity contrasts, process, selection, consistency, figures.
3. A filled progress update (from the pilot) and the final report (Dec 18).
4. `docs/DEVIATIONS.md`: every post-freeze change with its date and reason.

## 10. Decisions still open (team)
1. **GPT and Gemini model IDs** (and whether to pin dated snapshots). These are needed before the pilot.
2. **OE collaborator**: who, and by when.
3. **Raters**: who the two blinded raters are; is clinical training available?
4. **Leak-flagged pilot cases**: confirm the policy in T8.
5. **Licence**: confirm the MedR-Bench terms before publishing derived case files publicly.
