# Case curation SOP

**Goal:** turn the automatic draft (`data/curation/menu_review.csv`, one row per menu item) into a clean, frozen
case set. About 5–8 minutes per case. Two curators; double-curate every 5th case (RD-005, RD-010, …) independently,
for agreement.

## Before you start
* Open `menu_review.csv` in a spreadsheet. Keep `data/raw/...json` handy: look the case up by `pmcid` and read
  `raw_case` (the article) when anything is unclear.
* Put your initials in `curator` on every row you touch. **Freeze refuses to run without curator initials.**
* Never edit `text`. Results must stay exactly as MedR-Bench reports them.

## Per case
1. **Gold label (`gold`, read-only).** Check it against the article. If it is wrong or the case is not
   diagnosable from the information given, set `include_case = 0` on any row of the case and explain in `notes`
   (a spare replaces it).
2. **Synonyms** (first row of the case only, `;`-separated). Add accepted alternative names, eponyms,
   abbreviations, and the Orphanet name. Example: `Erdheim-Chester disease; ECD; polyostotic sclerosing histiocytosis`.
3. **`gold_is_rare`** (first row): `1` if the *principal* gold entity is itself an Orphanet rare disease, `0` if the case
   was flagged rare only through a secondary entity (e.g. "deep neck cellulitis … secondary to a rare cause").
4. **Leakage.** Read the stem (`cases_draft.jsonl`, or the SEL prompt). If the stem names or strongly implies the
   diagnosis (e.g. "known Down syndrome" when that is the answer, "diagnosed with X"), set `include_case = 0`.
   **Pilot cases** (RD-011, RD-019, RD-081, RD-086 are auto-flagged): don't drop them. Write `LEAK-CONFIRMED` or
   `LEAK-FALSE-ALARM` in `notes`; confirmed ones are excluded from the primary analysis via DEVIATIONS.md.
5. **Labels** must be neutral test *names*, never results.
   * Relabel every `Other investigations` row with a taxonomy label (see `src/raredx/menu.py: DISPLAY_ORDER`) or a
     comparably neutral name.
   * Write `DROP` as the label for items that are not tests (treatment, outcome, follow-up, "diagnosis after testing").
   * Aim for 5–10 items. Don't invent items. If one item merges clearly separate tests that the source reports separately,
     leave a `notes` entry; splitting is done by the case-prep lead in code, not in the spreadsheet.
   * **Pilot cases:** do not change labels. Their prompts are already distributed.
6. **Key findings (`key` = 1):** 1–3 items whose result is decisive for the gold diagnosis (the finding a clinician
   would say clinched it, typically histopathology, genetics, a specific assay or a pathognomonic image). Auto-flags
   (`oracle` = 1, the result text names the diagnosis) are pre-set to key; untick them if wrong. Base the decision on
   the article's discussion, not on what a model might guess.

## After curation
```bash
python scripts/01_build_cases.py freeze      # warnings: menu size out of range, no key finding
python scripts/02_build_prompts.py           # must print 90/90 identical
git add data/frozen && git commit -m "Freeze cases_v1"
```
Report curator agreement (Cohen's κ on `key` for the double-curated cases) in the methods section.
