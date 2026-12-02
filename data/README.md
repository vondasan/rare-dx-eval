# Data

| Folder | Contents | In git? |
|---|---|---|
| `raw/` | `diagnosis_957_cases_with_rare_disease_491.json` (MedR-Bench diagnosis subset, Qiu et al. 2025) | **No**. Obtain from the MedR-Bench release; check its licence before redistributing derived files |
| `legacy/` | Original pilot OpenEvidence sheet and run notes (source of the 30 pinned pilot cases) | Yes |
| `curation/` | Automatic draft (`cases_draft.jsonl`), curator sheet (`menu_review.csv`), screening log | Yes |
| `frozen/` | `pilot_case_map.json`; after freezing: `cases_v1.json` + `.sha256`, `prompts_v1.jsonl`, `random_pairs_v1.json` | Yes (immutable once frozen) |
