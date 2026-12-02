"""Parse MedR-Bench diagnosis records into structured cases.

MedR-Bench (Qiu et al., Nat Commun 2025) stores each case as a GPT-4o-written
markdown ``case_summary``. Formatting varies (bold vs plain field names, nested
or paragraph-style ancillary tests, multi-patient reports), so this parser is
deliberately forgiving and reports what it could not parse instead of guessing.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

STEM_FIELDS = [
    "Patient Information",
    "Chief Complaint",
    "History of Present Illness",
    "Past Medical History",
    "Personal History",
    "Family History",
]
EXAM_FIELD = "Physical Examination"
ANCILLARY_FIELD = "Ancillary Tests"
# Fields that sometimes appear but describe outcome/treatment/diagnosis -> never shown to models.
LEAKY_FIELD_PAT = re.compile(r"diagnos|treatment|outcome|management|course|autopsy|follow", re.I)

_FIELD_LINE = re.compile(
    r"^-\s*(?:\*\*)?\s*(?P<name>[A-Z][A-Za-z /&()'-]{2,60}?)\s*(?:\*\*)?\s*:\s*(?:\*\*)?\s*:?\s*(?P<val>.*)$"
)
_SUB_LINE = re.compile(r"^(?P<indent>\s+)(?:[-*•]|\d+[.)])\s+(?P<body>.*)$")
_HEADED = re.compile(r"^(?:\*\*)?(?P<head>[^:*]{2,80}?)(?:\*\*)?\s*:\s*(?:\*\*)?\s*(?P<text>.+)$")
_MULTI_CASE = re.compile(r"(?im)^\s*(?:#+\s*|[-*]\s*\*\*)?\s*(?:case|patient)\s*(?:2|ii|two)\b")
_SENT_SPLIT = re.compile(r"(?<=[.;])\s+(?=[A-Z])")


@dataclass
class Finding:
    heading: str | None
    text: str

    def as_line(self) -> str:
        return f"{self.heading}: {self.text}" if self.heading else self.text


@dataclass
class ParsedCase:
    pmcid: str
    stem: dict[str, str]
    physical_exam: str
    ancillary: list[Finding]
    extra_fields: dict[str, str] = field(default_factory=dict)
    multi_case: bool = False
    problems: list[str] = field(default_factory=list)

    def stem_text(self) -> str:
        return "\n".join(f"{k}: {v}" for k, v in self.stem.items() if v)


def _clean(s: str) -> str:
    s = s.replace("**", "").strip()
    return re.sub(r"\s+", " ", s).strip(" -")


def _canonical(name: str) -> str:
    n = _clean(name).rstrip(":").strip()
    low = n.lower()
    for f in STEM_FIELDS + [EXAM_FIELD]:
        if low == f.lower():
            return f
    if low.startswith("ancillary tests"):
        return ANCILLARY_FIELD
    return n


def _split_headed(body: str) -> Finding:
    body = body.strip()
    m = _HEADED.match(body)
    if m and len(m.group("head").split()) <= 8:
        return Finding(_clean(m.group("head")), _clean(m.group("text")))
    return Finding(None, _clean(body))


def parse_case_summary(pmcid: str, summary: str) -> ParsedCase:
    lines = summary.replace("\r", "").split("\n")
    fields: dict[str, list[str]] = {}
    order: list[str] = []
    current: str | None = None
    for raw in lines:
        if not raw.strip():
            continue
        m = _FIELD_LINE.match(raw) if not raw[:1].isspace() else None
        if m:
            current = _canonical(m.group("name"))
            if current in fields:  # second patient in a multi-case report: keep first only
                current = f"{current}#dup"
            fields[current] = [m.group("val")]
            order.append(current)
        elif current is not None:
            fields[current].append(raw)

    multi = bool(_MULTI_CASE.search(summary)) or any(k.endswith("#dup") for k in fields)
    problems: list[str] = []

    stem = {}
    for f in STEM_FIELDS:
        vals = fields.get(f)
        stem[f] = _clean(" ".join(v.strip() for v in vals)) if vals else ""
        if not vals:
            problems.append(f"missing:{f}")

    exam = _clean(" ".join(v.strip() for v in fields.get(EXAM_FIELD, [])))
    if not exam:
        problems.append(f"missing:{EXAM_FIELD}")

    ancillary = _parse_ancillary(fields.get(ANCILLARY_FIELD, []))
    if not ancillary:
        problems.append("missing:ancillary")

    extra = {
        k: _clean(" ".join(v)) for k, v in fields.items()
        if k not in STEM_FIELDS and k not in (EXAM_FIELD, ANCILLARY_FIELD) and not k.endswith("#dup")
    }
    return ParsedCase(pmcid, stem, exam, ancillary, extra, multi, problems)


def _parse_ancillary(block: list[str]) -> list[Finding]:
    if not block:
        return []
    inline, rest = block[0].strip(), block[1:]
    items: list[tuple[int, str]] = []
    for raw in rest:
        m = _SUB_LINE.match(raw)
        if m:
            items.append((len(m.group("indent")), m.group("body")))
        elif items:  # continuation line
            items[-1] = (items[-1][0], items[-1][1] + " " + raw.strip())
        else:
            inline = (inline + " " + raw.strip()).strip()

    findings: list[Finding] = []
    if items:
        base = min(i for i, _ in items)
        for indent, body in items:
            if indent > base and findings:  # nested detail -> append to parent
                findings[-1].text = _clean(findings[-1].text + "; " + body)
            else:
                findings.append(_split_headed(body))
        # nested bullets under a heading-only parent ("- Laboratory Findings:" + children)
        findings = [f for f in findings if f.text]
    inline = _clean(inline).strip(":").strip()
    if inline:
        # Paragraph-style text: one finding per sentence; categorised later in menu.py.
        sents = [_split_headed(s) for s in _SENT_SPLIT.split(inline) if len(s) > 3]
        findings = sents + findings
    return findings


def primary_system(record: dict) -> str:
    cats = record.get("body_category") or []
    return cats[0] if cats else "Unclassified"


def gold_label(record: dict) -> str:
    return _clean(record["generate_case"]["diagnosis_results"]).rstrip(".")


def title(record: dict) -> str:
    """First non-empty line of the raw case report = the article title (used for source-retrieval checks)."""
    for line in record.get("raw_case", "").split("\n"):
        if line.strip():
            return line.strip()
    return ""
