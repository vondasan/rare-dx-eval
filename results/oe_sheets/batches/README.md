# OpenEvidence batches (free account)

30 batches × 10 cases × FULL/SEL/RAND = 30 conversations per batch (≥ 40 messages: each SEL row is 2 messages,
plus any re-asks). **Work in batch order.** Each batch holds complete case triplets, so you can stop after any batch
and everything collected so far is usable.

| Batches | Tier | What finishing it buys |
|---|---|---|
| 01–03 | 30 pilot cases, repeat 1 (90 conv.) | **Minimum viable OE result** (fallback level C): OE vs 3 models on the pilot cases |
| 04–10 | other 70 cases, repeat 1 (210 conv.) | All 100 cases × 1 repeat: H1/H3 with full power on repeat 1 |
| 11–20 | all cases, repeat 2 | Run-to-run variability for OE |
| 21–30 | all cases, repeat 3 | Full design (matches the API models) |

## Per batch
1. Open `oe_batch_NN_<tier>.html` in Chrome/Safari/Firefox (double-click; works offline). Enter your initials.
2. For each row, in order: **new OE chat** → *Copy prompt* → paste in OE → paste OE's full answer back.
   SEL rows: type the two letters OE chose, then *Copy turn-2 prompt* → paste in the **same** OE chat.
   If the format check shows ⚠, use the re-ask button **once** (same chat) and tick *re-asked*.
3. Answers autosave in that browser. When done (or at the end of a session) click **Download filled CSV**.
4. Put the downloaded file in `results/oe_sheets/filled/` and run:
   `python scripts/04_openevidence.py ingest results/oe_sheets/filled/*.csv` (re-ingesting a file is safe; the latest copy wins).

## Rules (same protocol as the API models)
* Fresh chat for every row; never reuse a chat; don't click OE's suggested follow-ups.
* Exactly one re-ask per turn; if it still fails, leave it: it is scored as a miss (intention-to-treat).
* If OE refuses, hits a usage limit, or errors: **don't record a partial answer**. Write it in *Notes*, leave *Answer*
  empty, and redo the row later in a new chat (usage-limit messages are not results).
* Don't edit or "help" the prompt. Don't paste anything else into the chat.
* Keep the batch order; within a batch keep the row order (it is randomised so condition isn't confounded with time).

`manifest.csv` lists the cases in each batch. The plain `oe_batch_NN_*.csv` files are the empty sheets (same content
as the worksheets) in case you prefer filling a spreadsheet; then use `python scripts/04_openevidence.py turn2 <case> <L1> <L2>`
for the SEL second turn.
