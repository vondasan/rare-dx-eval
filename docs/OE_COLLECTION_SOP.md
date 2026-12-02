# OpenEvidence collection SOP

OpenEvidence (OE) must be collected **by hand** by a verified account holder. Do not script or automate the web
interface: that would breach OE's terms of service.

## Setup
**Free / rate-limited account (current plan, 2026-12-01):** use the prioritised batches instead of one big sheet:
```bash
python scripts/04_openevidence.py batches --cases-per-batch 10
# -> results/oe_sheets/batches/oe_batch_NN_<tier>.{html,csv} + manifest.csv + README.md
```
Open each `.html` worksheet offline, work in batch order, download the filled CSV, then `ingest`. See the README there.

**Original (single sheet per repeat):**
```bash
python scripts/04_openevidence.py make --cases pilot --repeat 1 --collectors AB,CD,EF
# -> results/oe_sheets/oe_pilot_r1.csv  (rows already shuffled; each row assigned to a collector)
```
Use `--cases all --repeat 2` etc. for later batches. Work through **your** rows in `order`.

## For every row
1. Open a **new chat** in OE (never continue an old one). Don't use follow-up suggestions.
2. Paste `prompt_turn1` exactly as written.
3. **FULL / RAND rows:** copy OE's *entire* answer into `raw_response`, including the references section. Paste
   OE's cited references into `citations`, one per line, as `title | url`.
4. **SEL rows:**
   * Copy OE's first answer into `raw_response_turn1`, and the two letters into `choices` (e.g. `C, F`).
   * If OE did not give two valid letters, send this once in the same chat:
     *"Your previous answer was not in the required format. Please choose exactly TWO different examinations from
     the list and reply in exactly this format: CHOICES: <letter>, <letter>"*, then set `format_retry` = 1.
   * Run `python scripts/04_openevidence.py turn2 RD-001 C F`, paste the output **into the same chat**, put the
     printed prompt in `prompt_turn2`, and put OE's answer in `raw_response` (and the references in `citations`).
5. If the diagnosis list is not numbered 1–3, send once:
   *"Your previous answer was not in the required format. Please reply again with the three most likely diagnoses,
   ranked, in exactly this format and nothing else: 1. <diagnosis> 2. <diagnosis> 3. <diagnosis>"*, add 1 to
   `format_retry`, and paste the new answer into `raw_response`.
6. Leave `dx1–dx3` **empty** unless the parser cannot read the answer (the ingest step parses `raw_response`).
7. Fill `collected_at` (ISO date-time, e.g. `2026-11-30T14:05`) and write anything odd (refusal, error, OE asked a
   question) in `notes`.

## Quality control
* Every evening: `python scripts/04_openevidence.py ingest results/oe_sheets/*.csv` and read the warnings.
* A second collector re-checks 10% of rows (copy fidelity, choices, citations).
* Work in short blocks. Throughput is roughly 25–30 rows/hour (SEL rows take longer).

## Deadlines
* **Dec 2:** no verified account → the team switches to fallback level C/D (PLAN.md §7.1).
* **Dec 9:** under 80% of repeat-3 rows done → OE stops at 2 repeats (logged in DEVIATIONS.md).
