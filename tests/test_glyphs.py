"""Rupee-glyph normalisation 'H' -> '₹' (finllm.glyphs)."""
import pytest

from finllm.glyphs import banks_using_h, classify, normalise, normalise_record
from finllm.validation import validate_record


@pytest.mark.parametrize("text,kind", [
    ("networth increased by H 3,283.11 crore", "rupee"),          # unit after
    ("loans H10- 50 Lakh", "rupee"),                              # range + unit
    ("H 8002,29,22 thousand", "rupee"),
    ("Equity shares of H1 each", "rupee"),                         # marker after
    ("H 5/- each", "rupee"),
    ("dividend H13.70 per equity share", "rupee"),
    ("having a face value H 5 for the year", "rupee"),             # marker before
    ("H1 FY25 results", "not_rupee"), ("H2 FY25", "not_rupee"), ("H1FY23 headline", "not_rupee"),
    ("improved in H2-2025.", "not_rupee"), ("H2H connectivity", "not_rupee"), ("SBI H1 2025", "not_rupee"),
    ("income increased by H800–H900 for farmers", "ambiguous"),
    ("H 12 was noted", "ambiguous"),
])
def test_classification_for_a_bank_using_h(text, kind):
    assert classify(text, True)[0][2] == kind


def test_formatted_amount_needs_bank_evidence():
    assert classify("does not exceed H 10,000.", True)[0][2] == "rupee"
    assert classify("does not exceed H 10,000.", False)[0][2] == "ambiguous"


def test_words_are_untouched():
    assert classify("HDFC Bank and H.R. policy", True) == []
    assert normalise("CHAPTER H1 FY25", True)[0] == "CHAPTER H1 FY25"


def test_banks_using_h():
    assert banks_using_h([("kotak_fy2025", "x H 3,283.11 crore"), ("icici_fy2025", "H2 FY25 and ₹ 5 billion")]) == {"kotak"}


def test_record_normalisation_keeps_grounding_and_is_recorded(demo):
    r = demo[0]
    r["context"] = r["context"].replace("₹4,210 crore", "H 4,210 crore")
    r["response"] = r["response"].replace("₹4,210 crore", "H 4,210 crore")
    normalise_record(r, True)
    assert "H 4,210" not in r["context"] and "₹ 4,210 crore" in r["context"]
    assert set(r["normalised_fields"]) == {"context", "response"} and r["normalisation"]["rule"]
    validate_record(r)
    assert r["verification_status"] == "auto-checked", r["checks"]
    assert "glyph_ambiguous" not in r


def test_ambiguous_case_is_flagged_not_changed(demo):
    r = demo[0]
    r["context"] += " Income rose by H800–H900 per farmer."
    normalise_record(r, True)
    assert r["glyph_ambiguous"] and "H800" in r["context"]
