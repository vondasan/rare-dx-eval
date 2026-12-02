"""Case parsing, menu construction and leakage detection."""
from raredx.medr import parse_case_summary
from raredx.menu import (DISPLAY_ORDER, OTHER_LABEL, PHYSICAL_EXAM_LABEL, TAXONOMY, build_menu, categorize,
                         contains_phrase, label_phrases, stem_leaks)
from raredx.medr import Finding

BOLD_NESTED = """- **Patient Information:** 13-year-old male
- **Chief Complaint:** Severe left eye pain
- **History of Present Illness:** Eyelid edema; recent nasal congestion.
- **Past Medical History:** None reported.
- **Personal History:** None reported.
- **Family History:** None reported.
- **Physical Examination:** Febrile (39.5C).
- **Ancillary Tests:**
  - **Laboratory Findings:** Elevated CRP (306.9 mg/L), leukocytosis.
  - **NCCT Scan:** Thickened orbital tissue;
    small frontal epidural empyema.
  - **NCMRI Scan:** Confirmed findings."""

PLAIN_PARAGRAPH = """- Patient Information: 40-year-old woman
- Chief Complaint: Pelvic pain
- History of Present Illness: Two months of pain.
- Past Medical History: None.
- Personal History: None.
- Family History: None.
- Physical Examination: Tender pelvis.
- Ancillary Tests: Initial imaging (CT and MRI) showed a uterine lesion. Histopathological findings identified spindle cells. Immunohistochemical staining showed HMB-45 positivity."""

MULTI = BOLD_NESTED + "\n\n#### Case 2:\n- Patient Information: 60-year-old male\n- Chief Complaint: Weakness"


def test_parse_bold_nested():
    p = parse_case_summary("PMC1", BOLD_NESTED)
    assert p.stem["Chief Complaint"] == "Severe left eye pain"
    assert p.physical_exam.startswith("Febrile")
    assert [f.heading for f in p.ancillary] == ["Laboratory Findings", "NCCT Scan", "NCMRI Scan"]
    assert "epidural empyema" in p.ancillary[1].text  # continuation line joined
    assert not p.multi_case and not p.problems


def test_parse_paragraph_ancillary_split_into_sentences():
    p = parse_case_summary("PMC2", PLAIN_PARAGRAPH)
    assert len(p.ancillary) == 3
    cats = [categorize(f) for f in p.ancillary]
    assert cats[1] == cats[2] == "Biopsy / histopathology"


def test_multi_case_flagged():
    assert parse_case_summary("PMC3", MULTI).multi_case


def test_categorize_specific_before_generic():
    assert categorize(Finding("Genetic testing", "Heterozygous GBA mutations")) == "Genetic testing"
    assert categorize(Finding("PET/CT", "FDG-avid lesion")) == "PET imaging"
    assert categorize(Finding("CT angiography (CTA)", "occlusion")) == "Angiography"
    assert categorize(Finding("Laboratory Findings", "Elevated CRP")) == "Blood tests"
    assert categorize(Finding(None, "Bone marrow biopsy showed infiltration")) == "Bone marrow examination"
    assert categorize(Finding(None, "zzz")) == OTHER_LABEL


def test_menu_labels_are_neutral_taxonomy_labels():
    p = parse_case_summary("PMC1", BOLD_NESTED)
    menu = build_menu(p, ["epidural empyema"])
    allowed = {lab for lab, _ in TAXONOMY} | {PHYSICAL_EXAM_LABEL, OTHER_LABEL}
    assert all(m.label in allowed for m in menu)
    assert menu[0].label == PHYSICAL_EXAM_LABEL
    # same category merged into one item
    assert sum(m.label == "CT" for m in menu) == 1
    assert [m.label for m in menu] == sorted([m.label for m in menu], key=DISPLAY_ORDER.index)


def test_oracle_flag_when_result_names_diagnosis():
    p = parse_case_summary("PMC1", BOLD_NESTED)
    menu = build_menu(p, label_phrases("Frontal epidural empyema"))
    ct = next(m for m in menu if m.label == "CT")
    assert ct.oracle and ct.key


def test_label_phrases_drop_unrelated_orphanet_tags():
    ph = label_phrases("Gaucher Disease Type 3", ["Gaucher disease", "Oculomotor apraxia"])
    assert "gaucher disease" in ph and not any("apraxia" in p for p in ph)


def test_label_phrases_include_abbreviation_and_core():
    ph = label_phrases("Juvenile nasopharyngeal angiofibroma (JNA) with skull base erosion")
    assert "jna" in ph and "juvenile nasopharyngeal angiofibroma" in ph


def test_stem_leak_whole_word_only():
    ph = label_phrases("Tetanus")
    assert stem_leaks("History: suspected tetanus after injury", ph)
    assert not contains_phrase("tetanustoxoid", ph)
