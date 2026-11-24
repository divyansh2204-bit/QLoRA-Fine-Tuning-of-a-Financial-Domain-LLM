import pytest

from finllm.numbers import check_grounding, declared_units, digits_key, extract_mentions, fy_keys

SRC = ("Standalone net profit grew by 12.88% to ₹80,032 crore in FY 2026. Deposits (₹ in crore) 27,14,715 "
       "23,79,786. ICICI: total deposits ₹ 17,946.25 billion. PCR 3.5x; NIM fell 29 bps. Dividend Rs. 8 per share.")


def g(resp, src=SRC, **kw):
    return check_grounding(resp, src, fy_label="2025-26", financial_year="FY2026", **kw)


@pytest.mark.parametrize("raw,key", [("27,14,715", "2714715"), ("2,714,715", "2714715"), ("8.00", "8"),
                                     ("80,032.50", "80032.5"), ("0.50", "0.5"), ("007", "7")])
def test_digits_key(raw, key):
    assert digits_key(raw) == key


def test_exact_value_and_unit_pass():
    r = g("SBI's standalone net profit rose 12.88% to ₹80,032 crore in FY2025-26.")
    assert r.ok, r.to_dict()
    assert {v.status for v in r.verdicts} == {"exact", "year_ok"}


def test_crore_vs_billion_is_a_unit_mismatch():
    r = g("Net profit was ₹80,032 billion.")
    assert not r.ok and r.failures[0].status == "unit_mismatch"
    r2 = g("Total deposits were ₹17,946.25 crore.")
    assert not r2.ok and r2.failures[0].status == "unit_mismatch"


def test_billion_matches_billion():
    assert g("Total deposits were ₹17,946.25 billion.").ok


def test_indian_and_western_grouping_are_equal_and_table_unit_applies():
    r = g("Deposits were ₹2,714,715 crore.")
    assert r.ok and r.verdicts[0].status == "table_unit"


def test_rounded_or_converted_values_are_rejected():
    assert not g("Deposits were ₹27.15 lakh crore.").ok
    assert not g("Net profit grew 13%.").ok
    assert not g("Net profit was about ₹80,000 crore.").ok


def test_computed_difference_is_rejected():
    # 27,14,715 - 23,79,786 = 3,34,929: not printed in the source
    assert not g("Deposits rose by ₹3,34,929 crore.").ok


def test_ratio_units():
    assert g("PCR was 3.5x and NIM fell 29 basis points.").ok
    assert not g("NIM fell 29%.").ok


def test_currency_only_amount():
    assert g("The dividend was ₹8 per share.").ok


def test_years_must_come_from_source_or_metadata():
    assert g("In FY2026 and FY2025-26 profit rose 12.88%.").ok
    assert not g("In FY2019 profit rose 12.88%.").ok


def test_plain_numbers_and_numbers_from_question():
    src = "The Bank has 22,542 branches."
    assert check_grounding("It has 22,542 branches.", src).ok
    assert not check_grounding("It has 22,500 branches.", src).ok
    assert check_grounding("Over 5 years it has 22,542 branches.", src, extra_allowed="in 5 years?").ok


def test_source_line_and_bullets_are_ignored():
    r = g("- Net profit was ₹80,032 crore.\n- It grew 12.88%.\n\nSource: SBI Annual Report 2025-26, PDF pp. 48-50")
    assert r.ok, r.to_dict()


def test_declared_units():
    assert declared_units("Schedule 3 (000s omitted)") == {"thousand"}
    assert "crore" in declared_units("(₹ in crore)")
    assert "billion" in declared_units("₹ in billion")
    assert "percent" not in declared_units("rose 5%")      # a single % sign does not declare a table unit


def test_fy_keys():
    k = fy_keys("2022-23", "FY2023")
    assert {"fy:2022-23", "year:2023", "year:2022"} <= k


def test_extract_mentions_kinds():
    ms = extract_mentions("In FY2024-25 the bank earned ₹1,234 crore (12.5%) in 2024.")
    kinds = {(m.raw, m.kind, m.unit) for m in ms}
    assert ("FY2024-25", "fy", None) in kinds
    assert ("1,234", "value", "crore") in kinds
    assert ("12.5", "value", "percent") in kinds
    assert ("2024", "year", None) in kinds
