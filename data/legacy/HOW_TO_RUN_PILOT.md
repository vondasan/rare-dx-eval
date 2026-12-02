# Pilot run (30 cases, repeat 1) for the Nov 25 update

Run every command from the `week1` folder.

## 1. OpenEvidence (by hand, about 3 hours; split it across the team)
Fill in `results/openevidence_pilot.csv`, which has 90 rows.
- For a FULL or RAND row, paste `prompt_turn1` into a new OpenEvidence chat. Paste the whole answer into `raw_response`, and put the three diagnoses in `dx1`, `dx2` and `dx3`.
- For a SEL row, paste `prompt_turn1` and write the two letters OpenEvidence picks in `choices` (e.g. `C,F`). Then, in the same chat, paste the output of `python scripts/turn2.py RD-001 C F`, and fill in the answer as above.
- Fill in `collected_at` and `collector`. Use a fresh chat for every row.

## 2. GPT, Gemini, Claude (scripted)
Install the clients with `pip install openai google-genai anthropic`. Set OPENAI_API_KEY, GEMINI_API_KEY and ANTHROPIC_API_KEY, then run:

    python scripts/run_api.py --system GPT    --model <exact id> --prompts prompts/prompts_all.jsonl --cases cases_v1.json --out results/gpt.jsonl    --only-cases-file prompts/pilot_cases.json --repeats 1
    python scripts/run_api.py --system Gemini --model <exact id> ... --out results/gemini.jsonl ...
    python scripts/run_api.py --system Claude --model claude-opus-5-5 ... --out results/claude.jsonl ...

Each system has 90 prompts. A run can be stopped and started again; it skips the prompts already done. Record each model id and its settings in the Settings sheet.

## 3. Score and make tables and figures
    pip install matplotlib openpyxl
    python scripts/analyze.py

Fill in `verdict` (Match, Partial or Miss) in `results/out/to_review.csv`, save the file as `results/manual_scores.csv`, then run the script again. The tables and figures are written to `results/out/`.
`python scripts/case_set_figs.py` rebuilds Table 1 and Figure 1.
