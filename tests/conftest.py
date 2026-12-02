import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

LEGACY = ROOT / "data/legacy/openevidence_pilot.csv"
RAW = ROOT / "data/raw/diagnosis_957_cases_with_rare_disease_491.json"


def make_case(case_id="RD-900", n_menu=6, gold="Gaucher disease type 3", keys=(5,), pilot=False):
    labels = ["Physical examination", "Blood tests", "MRI", "Ultrasound", "Eye examination", "Genetic testing",
              "CT", "X-ray", "Biopsy / histopathology", "Endoscopy"][:n_menu]
    return {
        "case_id": case_id, "pmcid": f"PMC{case_id[-3:]}0000", "title": "A rare case of something", "gold": gold,
        "synonyms": ["Neuronopathic Gaucher disease"], "system": "Blood, Heart and Circulation",
        "stem": {"Patient Information": "4-year-old boy.", "Chief Complaint": "Joint swelling."},
        "menu": [{"label": l, "text": f"result of {l.lower()}.", "key": i in keys, "oracle": False,
                  "diagnostic_statement": False} for i, l in enumerate(labels)],
        "pilot": pilot,
    }


@pytest.fixture
def case():
    return make_case()


@pytest.fixture
def cases():
    return [make_case(f"RD-{i:03d}", n_menu=4 + i % 5, keys=(i % 4,)) for i in range(1, 13)]
