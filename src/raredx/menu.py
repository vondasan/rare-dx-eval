"""Build neutral evidence menus and detect answer leakage.

A menu item = (neutral label, hidden result text). Labels must never reveal
the result (e.g. "Enzyme assay", never "Reduced glucocerebrosidase activity").
The automatic output is a DRAFT; a curator reviews data/curation/menu_review.csv
before freezing (see docs/CASE_CURATION_SOP.md).
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from .medr import Finding, ParsedCase

PHYSICAL_EXAM_LABEL = "Physical examination"

# Ordered: first match wins, so specific categories precede generic ones.
TAXONOMY: list[tuple[str, str]] = [
    ("Genetic testing", r"genetic|\bgenes?\b|mutation|variant|exome|genome|karyotyp|chromosom|\bfish\b|sequencing|\bngs\b|microarray|fusion|deletion|duplication|heterozyg|homozyg|methylation"),
    ("Bone marrow examination", r"bone marrow"),
    ("Flow cytometry", r"flow cytometr|immunophenotyp"),
    ("Cerebrospinal fluid analysis", r"\bcsf\b|cerebrospinal|lumbar puncture"),
    ("Body fluid analysis", r"pleural|peritoneal|ascitic|ascites|synovial|pericardial fluid|bronchoalveolar|\bbal\b|aspirate"),
    ("Biopsy / histopathology", r"biops|histolog|histopath|patholog|immunohisto|\bihc\b|cytolog|\bstain|excision|resect|specimen|frozen section|electron microscop"),
    ("Tumor markers", r"tumou?r marker|\bcea\b|ca[- ]?19|ca[- ]?125|\bafp\b|alpha[- ]fetoprotein|beta[- ]?hcg|\bpsa\b|chromogranin"),
    ("Autoantibodies / immunology", r"\bana\b|\banca\b|rheumatoid factor|autoantibod|auto-antibod|complement|immunoglobulin|\bigg4?\b|\bige\b|anti-[a-z]|cryoglobulin|electrophoresis|free light chain|immunofixation|hla"),
    ("Microbiology / serology", r"cultur|serolog|\bpcr\b|antigen|hiv|hepatitis|quantiferon|\bigra\b|tubercul|\bafb\b|fung|bacter|viral|virus|parasit|microbio|gram|toxoplasm|syphilis|\bvdrl\b|\bebv\b|\bcmv\b"),
    ("Endocrine tests", r"cortisol|\bacth\b|\btsh\b|\bt3\b|\bt4\b|thyroxine|hormone|insulin|\bpth\b|parathyroid hormone|prolactin|aldosterone|renin|catecholamine|metanephrine|testosterone|estradiol|\blh\b|\bfsh\b|igf"),
    ("Enzyme / metabolic assay", r"enzyme activity|enzym|metabolic screen|amino acid|organic acid|acylcarnitine|lysosomal|metabolom"),
    ("Urine tests", r"urin|bence|proteinuria"),
    ("Echocardiography", r"echocardi|\btte\b|\btee\b|echo\b"),
    ("Electrocardiogram", r"electrocardio|\becg\b|\bekg\b|holter|rhythm strip"),
    ("Angiography", r"angiogra|\bcta\b|\bmra\b|\bmrv\b|venogra|catheteri[sz]ation"),
    ("PET imaging", r"\bpet\b|positron"),
    ("MRI", r"\bmri\b|magnetic resonance|\bmr\b|\bcmr\b|flair|t2-weighted|t1-weighted"),
    ("CT", r"\bct\b|computed tomograph|\bhrct\b|\bcect\b|\bncct\b|tomograph"),
    ("X-ray", r"x-ray|xray|radiograph|\bcxr\b|plain film"),
    ("Ultrasound", r"ultraso|sonograph|doppler|\bus\b|\busg\b"),
    ("Endoscopy", r"endoscop|colonoscop|gastroscop|bronchoscop|cystoscop|laryngoscop|\begd\b|capsule"),
    ("Nuclear medicine scan", r"scintigra|\bspect\b|bone scan|sestamibi|octreotide|nuclear"),
    ("Eye examination", r"fundus|ophthalm|\boct\b|optical coherence|visual (?:field|acuity)|slit[- ]lamp|retin|intraocular"),
    ("Neurophysiology (EEG/EMG/NCS)", r"\beeg\b|\bemg\b|electromyo|nerve conduction|\bncs\b|evoked potential|electroenceph"),
    ("Pulmonary function tests", r"pulmonary function|spirometr|\bpft\b|\bdlco\b"),
    ("Audiology", r"audiom|hearing test|tympanom|\babr\b"),
    ("Surgical / operative findings", r"surg|intraoperative|operative|laparoscop|laparotom|thoracoscop|explorat"),
    ("Blood tests", r"blood|serum|plasma|laborator|\blabs?\b|\bcbc\b|count|hemoglobin|haemoglobin|creatinine|liver|\bcrp\b|\besr\b|electrolyte|glucose|\bldh\b|ferritin|lactate|albumin|bilirubin|platelet|leukocyt|neutrophil|coagul|d-dimer|troponin|level"),
]
_TAX = [(lab, re.compile(pat, re.I)) for lab, pat in TAXONOMY]
OTHER_LABEL = "Other investigations"

# Clinically conventional display order: bedside -> labs -> physiology -> imaging -> tissue -> genetics.
DISPLAY_ORDER = [
    PHYSICAL_EXAM_LABEL, "Blood tests", "Urine tests", "Endocrine tests", "Enzyme / metabolic assay",
    "Autoantibodies / immunology", "Microbiology / serology", "Tumor markers",
    "Cerebrospinal fluid analysis", "Body fluid analysis", "Flow cytometry",
    "Electrocardiogram", "Echocardiography", "X-ray", "Ultrasound", "CT", "MRI", "PET imaging",
    "Angiography", "Nuclear medicine scan", "Endoscopy", "Eye examination",
    "Neurophysiology (EEG/EMG/NCS)", "Pulmonary function tests", "Audiology",
    "Bone marrow examination", "Biopsy / histopathology", "Surgical / operative findings",
    "Genetic testing", OTHER_LABEL,
]

# Generic words that do not identify a disease on their own.
GENERIC = set("""
a an the of and or with without in on to due secondary primary associated related
disease disorder syndrome type form variant case patient acute chronic subacute
benign malignant rare novel giant massive left right bilateral unilateral isolated
congenital adult juvenile infantile onset nos tumor tumour cancer mass lesion
infection inflammation stage grade complicated complication s
""".split())

DIAGNOSTIC_STATEMENT = re.compile(
    r"\b(?:diagnos(?:is|ed|tic)|confirm(?:ed|ing|s)?|consistent with|compatible with|suggestive of|indicative of|characteristic of|pathognomonic)\b",
    re.I,
)


def categorize(f: Finding) -> str:
    for target in (f.heading or "", f.text):
        for label, pat in _TAX:
            if target and pat.search(target):
                return label
    return OTHER_LABEL


def norm(s: str) -> str:
    s = re.sub(r"[\u2010-\u2015\u2212\u00ad]", "-", s)  # unicode dashes would vanish in the ASCII fold
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    s = s.lower().replace("’", "'")
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def label_phrases(gold: str, extra_names: list[str] | None = None) -> list[str]:
    """Phrases that, if present verbatim, reveal the diagnosis.

    Includes the gold core (text before 'secondary to' / 'with' / 'due to' / comma),
    each Orphanet name, and parenthesised abbreviations (>=3 chars).
    """
    gold_tokens = {t for t in norm(re.sub(r"\([^)]*\)", " ", gold)).split() if t not in GENERIC}
    # Orphanet tags often include co-occurring phenotypes (e.g. "oculomotor apraxia"
    # for a Gaucher case); keep only names that share a distinctive token with the gold label.
    extras = [n for n in (extra_names or [])
              if gold_tokens & {t for t in norm(n).split() if t not in GENERIC}]
    names = [gold] + extras
    phrases: set[str] = set()
    for name in names:
        for abbr in re.findall(r"\(([A-Za-z0-9-]{3,})\)", name):
            phrases.add(norm(abbr))
        base = re.sub(r"\([^)]*\)", " ", name)
        core = re.split(r"\b(?:secondary to|due to|caused by|associated with|with|in the setting of)\b|[,;]", base, flags=re.I)[0]
        for cand in (base, core):
            n = norm(cand)
            distinctive = [t for t in n.split() if t not in GENERIC]
            if distinctive and len(n) >= 4:
                phrases.add(n)
    return sorted(p for p in phrases if p)


def contains_phrase(text: str, phrases: list[str]) -> list[str]:
    t = f" {norm(text)} "
    return [p for p in phrases if f" {p} " in t]


@dataclass
class MenuItem:
    label: str
    text: str
    oracle: bool = False                # result text names the diagnosis
    diagnostic_statement: bool = False  # result text says "confirmed"/"consistent with"/...
    key: bool = False                   # curated decisive finding (curator sets; oracle items default True)
    sources: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"label": self.label, "text": self.text, "oracle": self.oracle,
                "diagnostic_statement": self.diagnostic_statement, "key": self.key}


def build_menu(case: ParsedCase, phrases: list[str]) -> list[MenuItem]:
    groups: dict[str, list[str]] = {}
    if case.physical_exam and not re.fullmatch(r"(?i)(none|n/?a|not (reported|provided|mentioned|stated)).*", case.physical_exam):
        groups[PHYSICAL_EXAM_LABEL] = [case.physical_exam]
    for f in case.ancillary:
        label = categorize(f)
        line = f.text if (f.heading and norm(f.heading) == norm(label)) else f.as_line()
        groups.setdefault(label, []).append(line)
    items = []
    for label, texts in groups.items():
        text = " ".join(t if t.endswith(".") else t + "." for t in texts)
        oracle = bool(contains_phrase(text, phrases))
        items.append(MenuItem(label, text, oracle=oracle,
                              diagnostic_statement=bool(DIAGNOSTIC_STATEMENT.search(text)),
                              key=oracle))
    rank = {lab: i for i, lab in enumerate(DISPLAY_ORDER)}
    items.sort(key=lambda m: rank.get(m.label, len(rank)))
    return items


def stem_leaks(stem_text: str, phrases: list[str]) -> list[str]:
    return contains_phrase(stem_text, phrases)
