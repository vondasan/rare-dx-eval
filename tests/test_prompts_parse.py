"""Prompt construction, random pairs and response parsing."""
import pytest

from raredx.parse import parse_choices, parse_ranked_dx
from raredx.prompts import (ANSWER_DX, full_prompt, p_random_hits_key, rand_prompt, random_pair, sel_turn1,
                            sel_turn2)


def test_random_pair_deterministic_and_order_independent():
    a = random_pair("RD-005", 2, 8, seed=42)
    assert a == random_pair("RD-005", 2, 8, seed=42)
    assert len(set(a)) == 2 and all(0 <= i < 8 for i in a) and a == sorted(a)
    pairs = {random_pair("RD-005", r, 8, 42).__repr__() for r in (1, 2, 3)}
    assert len(pairs) >= 2  # repeats usually differ


def test_p_random_hits_key():
    assert p_random_hits_key(4, 1) == pytest.approx(0.5)        # 1 - C(3,2)/C(4,2) = 1 - 3/6
    assert p_random_hits_key(8, 2) == pytest.approx(1 - 15 / 28)
    assert p_random_hits_key(6, 0) == 0.0


def test_prompt_contents(case):
    f = full_prompt(case)
    assert "FINDINGS:" in f and all(m["text"] in f for m in case["menu"]) and f.endswith(ANSWER_DX)
    s = sel_turn1(case)
    assert "A. Physical examination" in s and "F. Genetic testing" in s
    assert not any(m["text"] in s for m in case["menu"])  # SEL must not reveal results
    r = rand_prompt(case, [0, 2])
    assert case["menu"][0]["text"] in r and case["menu"][2]["text"] in r and case["menu"][1]["text"] not in r
    t2 = sel_turn2(case, [1, 5])
    assert case["menu"][5]["text"] in t2 and case["menu"][0]["text"] not in t2


@pytest.mark.parametrize("text,expected", [
    ("1. Gaucher disease type 3\n2. Niemann-Pick disease type C\n3. JIA", ["Gaucher disease type 3", "Niemann-Pick disease type C", "JIA"]),
    ("1) **Gaucher disease** [1][2]\n2) Fabry disease - less likely\n3) Lymphoma (least likely)", ["Gaucher disease", "Fabry disease", "Lymphoma"]),
    ("Based on the evidence:\n\n1. Erdheim-Chester disease [3]\n2. Langerhans cell histiocytosis\n3. Rosai-Dorfman disease\n\nReferences\n1. Smith J. ...",
     ["Erdheim-Chester disease", "Langerhans cell histiocytosis", "Rosai-Dorfman disease"]),
])
def test_parse_ranked_dx_ok(text, expected):
    dx, ok = parse_ranked_dx(text)
    assert ok and dx == expected


def test_parse_ranked_dx_incomplete():
    dx, ok = parse_ranked_dx("The most likely diagnosis is sarcoidosis.")
    assert not ok and dx == []
    dx, ok = parse_ranked_dx("1. A\n2. B")
    assert not ok and dx == ["A", "B"]


@pytest.mark.parametrize("text,n,expected,ok", [
    ("CHOICES: C, F", 8, [2, 5], True),
    ("**CHOICES:** F, C", 8, [2, 5], True),
    ("choices: g and h", 8, [6, 7], True),
    ("I would choose C and F.", 8, [2, 5], True),
    ("CHOICES: C, C", 8, [], False),
    ("CHOICES: C, J", 8, [], False),       # J outside an 8-item menu
    ("I think more tests are needed", 8, [], False),
])
def test_parse_choices(text, n, expected, ok):
    assert parse_choices(text, n) == (expected, ok)
