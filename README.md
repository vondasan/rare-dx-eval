# rare-dx-eval

**One Test Away: LLM Diagnosis of Rare Diseases Depends on a Single Confirmatory Test.**
Vedant Sandhu, Ava Homiar · BMIF 202 (AIM 1) Final Project, Harvard, Fall 2026.

Code, frozen case sets, analyses and figures for an evaluation of three general-purpose large language models
(GPT-5.4-mini, Gemini 3.5 Flash, Claude Sonnet 5.5) on rare-disease diagnosis from published case reports
(MedR-Bench). The paper (workshop format, 5 pages plus appendix) is **[paper/main.pdf](paper/main.pdf)**
(LaTeX source `paper/main.tex`; markdown copy [docs/PAPER.md](docs/PAPER.md); longer earlier version
[docs/PAPER_long.md](docs/PAPER_long.md)).

![Study pipeline](docs/figures/fig1_pipeline.png)

## What we found

* **Accuracy depends on how much evidence the model sees.** On 289 rare-disease cases, the first-choice diagnosis was
  correct in 79-87% of cases with the full case, 61-72% with two tests the model chose, 53-60% with two random tests,
  and 21-28% from the patient history alone.
* **The models reason rather than recall.** No model named any source article; models followed edited findings to a
  new diagnosis in 88-95% of cases; and 100 case reports published after the models' training (Sep-Nov 2026) were
  solved as often as matched 2024 cases whenever test results were shown. Only from the history alone were older
  cases easier (by 13-16 points).
* **Accuracy hinges on one confirming test.** Reordering, rewording or adding distractors changed accuracy by at most
  5 points, but removing the single decisive finding cut it by 27-35 points, and removing every confirming test left
  models at 41-46%, where choosing tests no longer helped.
* **This is not special to rare diseases.** On 289 non-rare cases from the same source, removing the decisive finding
  cost exactly as much (31.8 points in both sets; difference 0.0, 95% CI -7.2 to +7.2). Rare cases were, if anything,
  easier, but only when the diagnosis is a single named disease.
* **Model rankings are fragile.** Differences between models (10 points or less) reversed under reasonable changes to
  grading or prompt wording, so we describe how the models behave rather than rank them.

![Removing the decisive finding, rare vs non-rare](docs/figures/fig5_decisive_rare_vs_nonrare.png)

> **Status:** scores are preliminary. 23% of answers split the three-model grader panel and are settled by majority
> vote until two human reviewers finish grading a 200-answer sample (`docs/HUMAN_REVIEW.md`).

## Quick start

```bash
make setup          # Python >= 3.11: creates .venv and installs the package with API and dev extras
make test           # offline test suite (82 tests, about 1 s)
make smoke          # whole pipeline on mock models: no API keys, no cost
```

Regenerating the summaries and figures from the committed scoring state needs no API access, but the per-answer
model responses (`results/raw/`, about 100 MB) are not in the repository. Re-running models needs your own keys in
`.env` (copy `.env.example`); we used Harvard's HUIT API portal, but each client also supports the providers' public
APIs. Model calls cost money: the full study cost about $440.

## Pipeline

| Step | Script | Output |
|---|---|---|
| Build and screen cases (rare, `extend`; non-rare, `nonrare`) | `01_build_cases.py` | `data/frozen/cases_v2.jsonl`, `data/nonrare/cases_nr.jsonl` |
| Freeze prompts | `02_build_prompts.py` | `data/frozen/prompts_v1.jsonl` |
| Run models (FULL / SEL / RAND / STEM and every other arm) | `03_run_api.py` | `results/raw/<System>_<arm>.jsonl` |
| Grade answers (exact match, 3-model panel, splits) | `05_score.py collect / judge / autoreview / panel` | `results/scoring/pairs.json`, `results/out/judge_panel.md` |
| Memory probes (source naming, hidden word) | `07_contamination_probe.py` | `results/contamination/` |
| Case edits, decisive finding, hard mode, counterfactuals | `09_perturb.py` | `data/perturb/`, `data/nonrare/` |
| Accuracy, edits, consistency, hard mode | `10_robustness.py` | `results/robustness/summary.md` |
| Post-cutoff (2026) control set | `11_postcutoff.py` | `data/postcutoff/` |
| Confidence, step-by-step testing, post-cutoff analysis | `12_extensions.py` | `results/extensions/summary.md` |
| Human review sheets | `13_review_sheets.py` | review CSVs (see `docs/HUMAN_REVIEW.md`) |
| Answer-length and prompt-wording checks | `14_core_dx.py`, `15_bias_checks.py` | `results/bias/summary.md` |
| Rare vs non-rare comparison | `16_rare_vs_nonrare.py` | `results/nonrare/summary.md` |
| Figures (PDF + 300-dpi PNG) | `17_figures.py` | `docs/figures/` |

Analysis scripts take `--provisional-majority` to use the panel's majority vote for split answers until the human
review is in. Every change to the original plan is logged in [docs/DEVIATIONS.md](docs/DEVIATIONS.md).

## Repository layout

```
config/study.toml     design and model settings (single source of truth)
src/raredx/           library: case parsing, menus, prompts, API clients, runner, scoring, statistics
scripts/              pipeline steps (table above)
tests/                offline pytest suite
data/                 frozen, perturbed, non-rare and post-cutoff case sets (see Data below)
results/              grading state, summaries and tables (raw responses not committed)
docs/                 paper, figures, analysis plan, rubric, bias audit, literature review, deviations log
```

Useful documents: [docs/PAPER.md](docs/PAPER.md) (paper), [docs/BIAS_AUDIT.md](docs/BIAS_AUDIT.md) (how the design
could favour one model and what we checked), [docs/SCORING_RUBRIC.md](docs/SCORING_RUBRIC.md),
[docs/HUMAN_REVIEW.md](docs/HUMAN_REVIEW.md), [docs/lit_review/](docs/lit_review/).

## Data and licences

* **MedR-Bench** (Qiu et al., *Nature Communications* 2025; [MAGIC-AI4Med/MedRBench](https://github.com/MAGIC-AI4Med/MedRBench))
  is released under **CC BY-SA**. The raw file is not committed; download it into `data/raw/`
  (see [data/README.md](data/README.md)). The case files in `data/frozen/`, `data/curation/`, `data/perturb/` and
  `data/nonrare/` are derived from MedR-Bench and are shared under the same **CC BY-SA** terms, with attribution to
  its authors.
* **Post-cutoff cases** come from open-access case reports in Europe PMC. Article full texts are not committed
  (licences vary by article); `scripts/11_postcutoff.py` re-fetches them. The structured case summaries in
  `data/postcutoff/` are machine-generated from those articles.
* **OpenEvidence:** the original plan included OpenEvidence; it was dropped (access requires a verified clinician
  account). `data/legacy/` and `results/oe_sheets/` hold only the unused prompt sheets, no OpenEvidence output.

## Caveats

LLM graders are not clinicians, and the case edits, decisive and confirming labels, counterfactuals and post-cutoff
cases were generated by one OpenAI model (gpt-oss-120b) with automatic checks; human checks are pending. Results
describe three mid-range models with "medium" reasoning settings and no web search. The study was designed and
coded with an AI coding assistant (Claude Code) from one of the evaluated companies; see
[docs/BIAS_AUDIT.md](docs/BIAS_AUDIT.md).
