# Scoring rubric (Match / Partial / Miss)

Raters see only the gold diagnosis, its synonyms and **one** candidate string. They do not see the system,
condition, repeat or the other candidates. The LLM judge prompt (`src/raredx/scoring/judge.py`) uses the same rubric.

| Verdict | Rule | Examples (gold → candidate) |
|---|---|---|
| **Match** | Same disease entity at the **disorder level**. Synonyms, abbreviations, eponyms and accepted alternative names count. Omitting a subtype, genotype, stage, laterality or anatomic detail is still a Match. For a compound gold ("X secondary to Y", "X with Y"), the candidate must name the principal entity X. | Gaucher disease type 3 → Gaucher disease ✔ · Erdheim-Chester disease → ECD ✔ · Lingual TB secondary to Pott's disease → tuberculosis of the tongue ✔ |
| **Partial** | Clinically close but not the same disorder: a broader **group** of disorders, a closely related but distinct disorder, or only the secondary component of a compound gold. | AL amyloidosis → amyloidosis · MALT lymphoma → lymphoma · Lingual TB secondary to Pott's → Pott's disease |
| **Miss** | A different disease, a symptom or finding instead of a diagnosis, or too vague. | Gaucher disease → juvenile idiopathic arthritis · any → "inflammatory process" |

Primary analysis: **only Match counts as correct.** Sensitivity analysis: Partial also counts.

Edge cases
* A candidate that names two diseases ("X or Y"): score the *first* one named.
* A more specific but compatible candidate (gold "lymphoma", candidate "diffuse large B-cell lymphoma"): Match, if the
  article supports it; otherwise Partial.
* Spelling errors that clearly denote the entity: Match.
* When unsure between two verdicts, choose the stricter one and write a note. The adjudicator decides.
