# rare-dx-eval

**Does clinical specialization improve rare-disease diagnosis? Evaluating evidence selection and interpretation in medical AI.**
BMIF 202 final project (Fall 2026).

We compare OpenEvidence, a literature-grounded clinical AI tool, with GPT, Gemini and Claude on 100 rare-disease
cases from MedR-Bench (Qiu et al., *Nat Commun* 2025). The aim is to find whether any advantage comes from
**choosing** better evidence or from **interpreting** it better.

| Condition | The system sees | Measures |
|---|---|---|
| FULL | Presentation + all exam/test results | Interpretation with nothing hidden |
| SEL | Presentation + menu of test names → picks 2 → gets those results | Selection + interpretation |
| RAND | Presentation + 2 pre-drawn random results (same for all systems) | Interpretation of uninformed evidence |

Selection gain = accuracy(SEL) − accuracy(RAND). A **search-parity arm** gives GPT and Gemini web search (Claude on Bedrock has no search tool),
addressing the main critique of Vishwanath et al. (*Nat Med* 2026). See **[PLAN.md](PLAN.md)** for the full design,
execution timeline, dependency bottlenecks and threats to validity.

## Quick start
```bash
make setup          # Python >= 3.11
make test           # offline test suite
make smoke          # whole pipeline on mock models, no API keys needed
```
Real runs need `config/study.toml` model ids, plus keys in `.env` (see `.env.example`):
```bash
set -a; source .env; set +a
python scripts/03_run_api.py --system Claude --cases pilot --repeats 1
```

## Data
`data/raw/diagnosis_957_cases_with_rare_disease_491.json` is the MedR-Bench diagnosis subset (957 cases, 491 rare).
It is **not committed**: obtain it from the MedR-Bench release and check its licence before redistributing anything
derived from it. `data/legacy/` holds the original pilot OpenEvidence sheet, from which the 30 pilot cases are recovered.

## Repository layout
```
config/study.toml        design + systems (single source of truth)
src/raredx/              library (parsing, menus, sampling, prompts, clients, runner, scoring, stats)
scripts/01..08_*.py      pipeline steps (build cases → prompts → run → OpenEvidence → score → analyze → probes → power)
tests/                   pytest suite (offline)
data/legacy|curation|frozen
results/                 raw responses (git-ignored), scoring state, out/ tables & figures
docs/                    analysis plan, SOPs, rubric, literature, system cards, deviations log
PLAN.md  CLAUDE.md
```

## Documents
* [PLAN.md](PLAN.md): plan of record, execution strategy, tests, bottlenecks, shortcomings
* [docs/ANALYSIS_PLAN.md](docs/ANALYSIS_PLAN.md): pre-specified statistics
* [docs/CASE_CURATION_SOP.md](docs/CASE_CURATION_SOP.md): how to curate menus and labels
* [docs/OE_COLLECTION_SOP.md](docs/OE_COLLECTION_SOP.md): how to collect OpenEvidence responses
* [docs/SCORING_RUBRIC.md](docs/SCORING_RUBRIC.md): Match / Partial / Miss
* [docs/SYSTEMS.md](docs/SYSTEMS.md): system cards (versions, settings, dates)
* [docs/LITERATURE.md](docs/LITERATURE.md): how prior work shaped each design choice
* [docs/COMPUTE_AND_ACCESS.md](docs/COMPUTE_AND_ACCESS.md): which Harvard/course resources give API access, and how we use them
* [docs/DEVIATIONS.md](docs/DEVIATIONS.md): protocol deviations log
