PY ?= .venv/bin/python

.PHONY: setup test draft freeze prompts smoke power

setup:            ## create venv and install everything
	python3 -m venv .venv && $(PY) -m pip install -q -e ".[api,dev]"

test:             ## unit + integration tests (offline, ~1 s)
	$(PY) -m pytest

draft:            ## parse/screen/sample -> data/curation/
	$(PY) scripts/01_build_cases.py draft

freeze:           ## apply curation -> data/frozen/cases_v1.json
	$(PY) scripts/01_build_cases.py freeze

prompts:          ## freeze prompts + verify pilot prompts are byte-identical
	$(PY) scripts/02_build_prompts.py

smoke:            ## full offline pipeline on mock clients (no keys, no cost)
	rm -rf results/mock
	for s in GPT Gemini Claude; do $(PY) scripts/03_run_api.py --system $$s --mock --cases-file data/curation/cases_draft.jsonl; done
	$(PY) scripts/05_score.py collect --results results/mock --cases-file data/curation/cases_draft.jsonl
	$(PY) scripts/05_score.py judge --mock --results results/mock --cases-file data/curation/cases_draft.jsonl
	$(PY) scripts/06_analyze.py --results results/mock --cases-file data/curation/cases_draft.jsonl --bootstrap 500

power:
	$(PY) scripts/08_power.py
