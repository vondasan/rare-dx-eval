# CLAUDE.md: guide for future Claude (and human) sessions

## What this project is
BMIF 202 final project (Harvard, Fall 2026). **Question:** does a specialized clinical AI system
(OpenEvidence, collected by hand) beat general LLMs (GPT, Gemini, Claude, via API) on rare-disease
diagnosis? If so, is it through *evidence selection* or *interpretation*? There are 100 MedR-Bench
rare-disease cases × 3 conditions (FULL / SEL / RAND) × 3 repeats, plus a search-parity arm.
Final report due **2026-12-18**.

Read first: `PLAN.md` (plan of record, bottlenecks, threats), then `docs/ANALYSIS_PLAN.md`.

## Invariants: do NOT break these without logging a deviation in `docs/DEVIATIONS.md`
1. **Frozen artifacts are immutable:** `data/frozen/cases_v1.json` (+ `.sha256`), `prompts_v1.jsonl`,
   `random_pairs_v1.json`. Never hand-edit them; regenerate only via scripts, and only before data collection.
2. **Prompt wording** in `src/raredx/prompts.py` is copied byte-for-byte from the legacy pilot sheet.
   `scripts/02_build_prompts.py` and `tests/test_cases_oe_clients.py::test_pilot_prompts_regenerate_byte_identical`
   must stay green. Do not "improve" the prompts.
3. **Random pairs** are seeded per `(seed, case_id, repeat)`. The 30 pilot cases keep their legacy
   repeat-1 pairs (`rand_pairs["1"]`). Every system gets the same pairs.
4. **Same protocol for every system:** fresh chat per prompt, exactly one re-ask on bad format, then
   intention-to-treat (`parse_ok=False` → miss). API errors are retried, never recorded as results.
5. **Study models are budget tiers: Claude Sonnet 5.5, GPT `gpt-5.4-mini`, Gemini `gemini-3.5-flash`** (DEVIATIONS #6–8). **Claude study model is Sonnet 5.5** (`us.anthropic.claude-sonnet-5-5`, budget decision); don't switch to Opus.
   **API budget is limited**: keep the guards in `scripts/03_run_api.py`/`src/raredx/budget.py` (projection, HUIT quota
   check, per-run cap); never bypass them with `--budget-usd` large values or `--yes` without the user's OK.
6. **No refusal fallbacks / model substitution** for Claude (or any system): a fallback would answer with
   a different model and confound the comparison. Log refusals instead.
7. **Unit of inference is the case.** Repeats are averaged within a case; bootstrap resamples cases with
   the same indices across systems (paired). Don't treat responses as independent.
8. **Mock data never mixes with real data:** mock runs write to `results/mock/`; real runs to `results/raw/`.
9. **Never automate the OpenEvidence web UI** (terms of service). OE is collected by humans via
   `scripts/04_openevidence.py make` → fill CSV → `ingest`.
10. **Blinding:** judge prompts and human review sheets must not contain system, condition, or repeat.
11. Don't commit secrets (`.env`) or the raw MedR-Bench JSON (`data/raw/` is git-ignored).

## Commands
```bash
cp .env.example .env       # then fill keys; scripts auto-load .env (shell vars win)
python scripts/00_check_api.py             # ping + multi-turn check per system (pennies)
make setup                 # venv + deps (numpy, matplotlib; SDKs via the [api] extra; pytest)
make test                  # ~61 offline tests, <1 s
make smoke                 # full pipeline on mock clients -> results/mock/out (no keys, no cost)

python scripts/01_build_cases.py draft     # parse/screen/sample -> data/curation/ (cases_draft.jsonl, menu_review.csv, screening_log.csv)
python scripts/01_build_cases.py freeze    # apply curated menu_review.csv -> data/frozen/cases_v1.json
python scripts/02_build_prompts.py         # freeze prompts + verify 90/90 pilot prompts identical
python scripts/03_run_api.py --system Claude --cases pilot --repeats 1   # pilot (resumable)
python scripts/03_run_api.py --system Claude                             # full main arm
python scripts/03_run_api.py --system GPT --arm search                   # search-parity arm (GPT, Gemini)
python scripts/03_run_api.py --system Claude --limit 1                   # 1-job live check
python scripts/04_openevidence.py make --cases pilot --repeat 1 --collectors AB,CD
python scripts/04_openevidence.py batches --cases-per-batch 10   # free-account plan: 30 prioritised batches + offline HTML worksheets
python scripts/04_openevidence.py turn2 RD-001 C F
python scripts/04_openevidence.py ingest results/oe_sheets/*.csv
python scripts/05_score.py collect | judge | sheets | import <csv..> | adjudicate <csv> | status
python scripts/06_analyze.py               # refuses if any verdict is pending (--allow-pending to override)
python scripts/09_export_report.py         # results/report/: REPORT.md + 17 CSVs + figures (same interim flags as 06)
python scripts/07_contamination_probe.py --system Claude
python scripts/08_power.py
```
Add `--cases-file data/curation/cases_draft.jsonl` to any script to work on the unfrozen draft.

## Code map (`src/raredx/`)
| Module | Role |
|---|---|
| `config.py` | loads `config/study.toml`; `assert_runnable()` blocks `REPLACE_ME` model ids |
| `medr.py` | forgiving parser for MedR-Bench `case_summary` markdown → stem / exam / ancillary findings |
| `menu.py` | 30-label neutral taxonomy, menu building, `label_phrases` + leak/oracle detection, `norm()` |
| `cases.py` | screening (exclusion reasons), stratified sampling around pinned pilot cases, id assignment |
| `pilot.py` | recovers pilot cases from `data/legacy/openevidence_pilot.csv`, matches them to PMC ids |
| `prompts.py` | frozen templates, `random_pair`, chance formula `p_random_hits_key` |
| `parse.py` | ranked-dx and CHOICES parsers (tolerant of markdown, citations, OE prose) |
| `clients/` | `anthropic_client`, `openai_client`, `gemini_client`, `mock`; provider-native history per conversation |
| `runner.py` | `Job`, `build_jobs` (seeded order), `run_job` (protocol), `run_all` (resume, retry, fsync append) |
| `oe.py` | OpenEvidence sheet creation (randomized, collector-balanced) and ingestion to the common schema |
| `scoring/` | `match` (tier-1 exact synonyms), `judge` (tier-2 blinded panel), `review` (tier-3 humans, precedence), `leakage` (source retrieval) |
| `stats.py` | case means, paired bootstrap, diff-in-diff, Holm, McNemar, Cohen/Fleiss κ, key-hit lift, power sim |
| `analysis.py` / `figures.py` | pre-specified tables and plots |
| `study.py` | load cases / results helpers used by scripts |

## Data flow and where state lives
```
data/raw/*.json ─01 draft─▶ data/curation/{cases_draft.jsonl, menu_review.csv, screening_log.csv}
                                 │ (humans curate menu_review.csv)
                          01 freeze ─▶ data/frozen/cases_v1.json(.sha256) ─02─▶ prompts_v1.jsonl, random_pairs_v1.json
03 run_api / 04 ingest ─▶ results/raw/<System>_<arm>.jsonl   (one record per response_id; *.errors.jsonl)
05 score ─▶ results/scoring/pairs.json (+ review_R*.csv, adjudicate.csv)
06 analyze ─▶ results/out/*.csv|md|png
```
`response_id = "<System>|<arm>|<case_id>|<condition>|<repeat>"`. Records carry the full turns, citations,
usage, `model_returned`, timestamps, and prompt sha256.

## Gotchas
* MedR-Bench formatting varies (bold vs plain, nested vs paragraph ancillary tests, multi-patient reports).
  If you change `medr.py`/`menu.py`, re-run `draft` and check the exclusion counts and the 90/90 pilot check.
* `norm()` maps unicode dashes to "-" *before* ASCII folding (otherwise "Erdheim–Chester" → "erdheimchester").
* Orphanet tags (`checked_rare_disease`) often include co-occurring phenotypes. `label_phrases` keeps only
  tags that share a distinctive token with the gold label.
* Claude Opus 5.5: no `temperature`, thinking can't be disabled, effort default is `medium` (pinned in config),
  server-side tools may return `pause_turn` (handled), assistant content is appended unchanged (preserved thinking).
* **Access routes (verified 2026-11-24):** one `HUIT_API_KEY` covers three HUIT portal products, each with its own
  $300/month quota (`00_check_api.py --quota`). GPT runs through the **portal OpenAI proxy v2**
  (`HUIT_OPENAI_BASE_URL`, native OpenAI API; GPT on HUIT Bedrock is blocked). Gemini runs through the portal Gemini proxy
  (`HUIT_GEMINI_BASE_URL` set → REST transport in `gemini_client.py`; unset → google-genai SDK with an AI Studio key). Claude runs through the **HUIT API Portal's
  AWS Bedrock gateway** (`provider = "anthropic_bedrock"`; `HUIT_BEDROCK_BASE_URL` set -> `AnthropicBedrock` InvokeModel
  client, portal key `HUIT_API_KEY` sent as Bearer; model = Bedrock id from the portal, e.g. `us.anthropic.claude-...-v1:0`;
  unset base URL -> direct AWS via `AnthropicBedrockMantle`). ChatGPT Edu has no API. See `docs/COMPUTE_AND_ACCESS.md`.
* **Claude on Bedrock has no server-side tools** (no web search) -> Claude is excluded from the search arm
  (`search_arm.systems = ["GPT", "Gemini"]`); the runner refuses `--arm search` for it.
* If Azure rejects `previous_response_id`/`store`, set `history_mode = "client"` for GPT.
* OpenAI web search has no domain block-list; Gemini grounding URIs are redirects, so source detection uses titles.
* Pilot labels (e.g. "Autoantibodies (ANA, RF)") differ from the taxonomy labels. That is expected: pilot menus are pinned verbatim.

## Current status / next steps (update this section as work progresses)
- [x] Repo rebuilt; 61 tests green; 30 pilot cases recovered and verified byte-identical
- [x] Draft 100 + 5 case set (`data/curation/`)
- [x] GPT model id = gpt-5.4-mini
- [x] Gemini model id = gemini-3.5-flash (HUIT proxy, REST transport)
- [x] Claude live check (Sonnet 5.5 via HUIT gateway) + 15-conversation live test: 15/15 parsed, ≈ $0.065
- [x] Claude pilot (90, ≈ $0.34) and GPT pilot (gpt-5.4-mini, 90, ≈ $0.63): see docs/PILOT_RESULTS.md
- [x] Gemini pilot (gemini-3.5-flash, 90, ≈ $1.79)
- [x] 3-family judge panel on pilot pairs (`05_score.py judge` is incremental; `05_score.py panel` → out/judge_panel.md)
- [x] 2026-11-30: case set frozen WITHOUT human curation (DEVIATIONS #9; 4 leak-flagged pilot cases reviewed and kept); prompts frozen (90/90 pilot identical)
- [x] 2026-11-30: main arm complete for Claude/GPT/Gemini (2,700/2,700, 0 failures, ≈ $25.5) + judge panel (≈ $12.7); interim results in docs/MAIN_RESULTS.md
- [ ] Human review of 1,015 split/audit pairs (`results/scoring/review_R1.csv`, `review_R2.csv`, regenerated 2026-11-30, empty)
- [ ] Curate scoring-side fields only (synonyms, key, gold_is_rare); menus/labels are frozen now
- [ ] OpenEvidence: free account only (DEVIATIONS #10); 30 batches generated 2026-12-01 in results/oe_sheets/batches/ (01–03 = pilot r1, 01–10 = all cases r1); none collected yet
- [ ] Search arm; contamination probe; final scoring; analysis; report
- **2026-12-01 PIVOT (DEVIATIONS #11–12): OpenEvidence dropped.** Study = contamination + robustness on 289 cases
  (`data/frozen/cases_v2.jsonl`, config `frozen_cases`). New pieces: STEM condition (`prompts.stem_prompt`),
  `scripts/09_perturb.py` (gpt-oss-120b generator via `clients/converse_client.py`) -> `data/perturb/p_*.jsonl`,
  `03_run_api.py --arm perturb --arm-name p_x --cases-file data/perturb/p_x.jsonl --workers N`,
  `07_contamination_probe.py --probe source|mask`, `05_score.py judge --workers / autoreview / sheets --sample 200`,
  `scripts/10_robustness.py --provisional-majority` -> `results/robustness/`. Deck: `docs/presentation/`.
- Note: `05_score.py judge` does not retry network (DNS) errors; it crashed once and was resumed. Harden if re-run.
- **2026-12-01 extensions (DEVIATIONS #13):** hard mode `p_noconfirm`; FULLC/STEMC confidence+abstention; SEQ priced
  sequential diagnosis; post-cutoff control `scripts/11_postcutoff.py` (PC- 100 cases Sep–Nov 2026 vs RS- 107
  re-structured 2024 cases). Analysis `scripts/12_extensions.py` -> docs/EXTENSIONS_RESULTS.md. Human validation
  package: docs/HUMAN_REVIEW.md + `scripts/13_review_sheets.py` (4 sheets, pending).
- **Paper draft:** docs/PAPER.md (2026-12-01). Bias checks: `scripts/14_core_dx.py` (rule-shortened answers, arm
  `coredx`), SEQ2/FULLC2 prompt variants, `scripts/15_bias_checks.py` -> results/bias/. Model rankings are fragile;
  frame results around shared condition effects (docs/BIAS_AUDIT.md).
- **2026-12-01 non-rare control (DEVIATIONS #14):** `01_build_cases.py nonrare` -> `data/nonrare/cases_nr.jsonl` (289 NR-);
  `09_perturb.py --cases-file --out-dir data/nonrare` -> p_dropkey/p_noconfirm; arms nr_main/nr_dropkey/nr_noconfirm;
  `scripts/16_rare_vs_nonrare.py --provisional-majority` -> results/nonrare/. Result: decisive-finding drop identical
  (−31.8 vs −31.8 pooled, DiD 0.0 [−7.2, 7.2]). Figures: `scripts/17_figures.py` -> docs/figures/ (8 figs, PDF+PNG).
  Paper restructured (docs/PAPER.md v2; v1 kept as docs/PAPER_v1.md). Spend ≈ $440 total.
