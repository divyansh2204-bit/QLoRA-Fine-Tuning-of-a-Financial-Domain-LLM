"""Phase C quality checks and the disclosed instruction repair. Positive cases mirror failure patterns observed in the
round-1 teacher output (paraphrased; Demo-style synthetic text)."""
import copy

import pytest

from finllm.prompts import PROMPT_VERSION_V2, build_teacher_messages
from finllm.quality import (check_comparative_claims, check_comparison_colocated, check_comparison_figures,
                            check_direction_consistency, check_instruction_is_request, check_metric_match,
                            check_target_language, quality_failures)
from finllm.repair import REPAIRABLE, is_repairable, repair_instruction
from finllm.schema import source_line
from finllm.validation import validate_record

# ----------------------------------------------------------------------------------------------- metric match
def test_metric_mismatch_casa_ratio_vs_casa_deposit_growth():
    assert check_metric_match("What was Demo Bank's CASA ratio in FY2099?",
                              "CASA deposits grew 12.1% in FY2099.") == ["metric_mismatch"]
    assert check_metric_match("What was Demo Bank's CASA ratio in FY2099?", "The CASA ratio was 41.2%.") == []


def test_bare_figure_is_not_a_metric_mismatch():
    assert check_metric_match("How many branches did Demo Bank have in FY2099?", "1,450 (as on March 31, 2099)") == []


def test_ratio_question_needs_ratio_answer():
    assert check_metric_match("What was Demo Bank's net interest margin ratio in FY2099?",
                              "Net interest margin was healthy.") == ["metric_mismatch"]


# ----------------------------------------------------------------------------------------------- comparatives
SRC_NO_TREND = "SYNTHETIC. Demo Bank's market share in new business premium was 3.82% in FY 2098-99. It has 120 branches."
SRC_TREND = "SYNTHETIC. The CASA ratio was 41.2% at the end of FY 2098-99, compared with 43.0% a year earlier."


def test_invented_year_on_year_claim_is_flagged():
    r = "Demo Bank's market share was 3.82% in FY 2098-99, an increase from the previous year."
    assert "unsupported_comparative" in check_comparative_claims(r, SRC_NO_TREND)


def test_stated_comparison_passes():
    assert check_comparative_claims("The CASA ratio decreased from 43.0% to 41.2%.", SRC_TREND) == []


def test_cue_elsewhere_in_chunk_does_not_support_claim():
    src = ("SYNTHETIC. Committee composition: ACB 75% COD 80% NRC 67%. "
           "Separately, deposits grew strongly compared with the previous year.")
    r = "The share of independent directors increased from 75% to 80% between March 2098 and March 2099."
    assert "unsupported_comparative" in check_comparative_claims(r, src)


def test_definitions_without_figures_are_not_comparative_claims():
    r = "Risk-weighted assets weight higher-risk assets more heavily. Demo Bank reports RWA of ₹5,000 crore."
    assert check_comparative_claims(r, "SYNTHETIC. RWA stood at ₹5,000 crore.") == []


@pytest.mark.parametrize("resp,bad", [
    ("The GDP growth rate increased from 9.2% in FY2098 to 6.5% in FY2099.", True),
    ("The opening provision decreased from ₹39.02 crore in 2098 to ₹45.99 crore in 2099.", True),
    ("Net interest margin fell from 3.98% to 3.69%.", False),
    ("The balance increased from ₹3,429.98 crore to ₹3,664.18 crore.", False),
    ("97% in FY2099, an increase from 92% in FY2098.", False),
    ("Gross NPA improved from 2.4% to 1.9%.", False),            # 'improved' is ambiguous for NPA: not judged
])
def test_direction_must_agree_with_figures(resp, bad):
    assert bool(check_direction_consistency(resp)) is bad


def test_compared_figures_must_come_from_one_statement():
    src = ("SYNTHETIC. The study found that 92% of children reported improved attendance.  97% reported increased "
           "confidence and 80% better communication.")
    assert check_comparison_colocated("comparison", "Attendance rose from 92% to 97%.", src) == \
        ["compared_figures_not_from_same_statement"]
    table = "(₹ in crore) Particulars 31st March, 2099 31st March, 2098 Opening Provision 45.99 39.02 Add: 16.26"
    assert check_comparison_colocated("comparison", "It rose from ₹39.02 crore to ₹45.99 crore.", table) == []
    assert check_comparison_colocated("fact_extraction", "x 1 and 2", "a") == []


def test_comparison_needs_two_distinct_figures():
    assert check_comparison_figures("comparison", "Market share increased from 11% to 11%.") == \
        ["comparison_without_two_figures"]
    assert check_comparison_figures("comparison", "It rose from 11% to 12%.") == []
    assert check_comparison_figures("summary", "one figure 5%") == []


# ----------------------------------------------------------------------------------------------- targets
def test_target_reported_as_actual():
    src = "SYNTHETIC. Demo Bank aims to grow its green loan book to ₹30,000 crore by fiscal 2101."
    assert check_target_language("What is Demo Bank's green loan book in FY2099?",
                                 "Demo Bank's green loan book is ₹30,000 crore.", src) == ["target_as_actual"]
    assert check_target_language("What is Demo Bank's green loan book in FY2099?",
                                 "It will reach ₹30,000 crore by fiscal 2101.", src) == ["target_as_actual"]
    assert check_target_language("What green loan target did Demo Bank set in FY2099?",
                                 "Demo Bank targets ₹30,000 crore by fiscal 2101.", src) == []


def test_accounting_terms_are_not_targets():
    src = "SYNTHETIC. Expected credit loss of ₹1,234 crore; liability valued with the projected unit credit method."
    assert check_target_language("What ECL did Demo Bank hold in FY2099?", "It held ₹1,234 crore of expected credit "
                                 "loss provisions.", src) == []


# ----------------------------------------------------------------------------------------------- instruction form
@pytest.mark.parametrize("ins,ok", [
    ("State Bank of India FY2026", False),
    ("Demo Bank FY2099 highlights", False),
    ("What was Demo Bank's net profit in FY2099?", True),
    ("Summarise Demo Bank's branch network in FY2099.", True),
    ("For Demo Bank's FY2099 annual report, how did the CASA ratio change?", True),
])
def test_instruction_must_be_a_question_or_request(ins, ok):
    assert (check_instruction_is_request(ins) == []) is ok


def test_demo_dataset_passes_all_quality_checks(demo):
    from finllm.validation import response_body
    for r in demo:
        assert quality_failures(r, response_body(r["response"])) == [], r["id"]


# ----------------------------------------------------------------------------------------------- repair
def _missing_bank_fy(demo):
    r = copy.deepcopy(demo[0])
    r["instruction"] = "What was the standalone net profit for the year?"
    validate_record(r)
    return r


def test_repair_only_for_bank_fy_failures(demo):
    r = _missing_bank_fy(demo)
    assert set(r["checks"]["failures"]) == REPAIRABLE and is_repairable(r["checks"]["failures"])
    assert not is_repairable(["instruction_missing_bank", "response_number_not_grounded"])
    assert not is_repairable([])


def test_repair_prefixes_metadata_never_changes_response_and_is_recorded(demo):
    r = _missing_bank_fy(demo)
    resp = r["response"]
    repair_instruction(r)
    assert r["instruction"] == "For Demo Bank's FY2099 annual report, what was the standalone net profit for the year?"
    assert r["response"] == resp and r["original_instruction"] == "What was the standalone net profit for the year?"
    assert r["repaired_fields"] == ["instruction"] and r["repair"]["version"]
    validate_record(r)                                          # ALL checks re-run
    assert r["verification_status"] == "auto-checked", r["checks"]
    assert r["response"].endswith(source_line(r["source"]))


def test_repaired_item_still_fails_other_checks(demo):
    r = _missing_bank_fy(demo)
    r["response"] = "Net profit was ₹9,999 crore.\n\n" + source_line(r["source"])
    validate_record(r)
    assert not is_repairable(r["checks"]["failures"])           # number failure: not eligible for repair


# ----------------------------------------------------------------------------------------------- prompt v2
def test_prompt_v2_requires_bank_and_fy_and_flat_json():
    item = {"id": "x", "task_category": "comparison", "company": "Demo Bank", "financial_year": "FY2099",
            "fy_label": "2098-99", "units": ["crore"], "is_table": False, "text": "SYNTHETIC excerpt",
            "prompt_version": PROMPT_VERSION_V2}
    sys_msg, user = [m["content"] for m in build_teacher_messages(item)]
    assert "MUST contain the bank name and the financial year" in sys_msg and "flat JSON" in sys_msg
    assert 'Use in the question: "Demo Bank" and "FY2099"' in user
    assert "Never add \"an increase from the previous year\"" in sys_msg
    for concrete in ("Axis", "CASA", "9.2%", "FY2024"):          # no copyable concrete examples
        assert concrete not in sys_msg + user
    v1 = build_teacher_messages({**item, "prompt_version": None})
    assert "Use in the question" not in v1[1]["content"]          # round 1 prompt unchanged


@pytest.mark.parametrize("ins,resp,bad", [
    ("What is the percentage of basic salary Demo Bank contributes to the NPS in FY2099?",
     "The Group contributes a certain percentage of the basic salary to the NPS.", True),
    ("What is the term 'net NPA ratio' and what value does Demo Bank report for it in FY2099?",
     "Net NPA is gross NPA net of provisions. The bank does not report a specific value for it.", True),
    ("How many branches did Demo Bank have in FY2099?", "Demo Bank had 1,450 branches.", False),
    ("What does the CASA ratio mean for Demo Bank in FY2099?", "It is the share of current and savings deposits.", False),
])
def test_quantitative_question_needs_a_figure(ins, resp, bad):
    from finllm.quality import check_quantitative_answer
    assert bool(check_quantitative_answer(ins, resp)) is bad


def test_comparison_gaps_found_in_round1_samples():
    from finllm.quality import check_comparison_figures as c, check_direction_consistency as d
    assert d("In FY2099 'Open' contributed ~6% to overall business, up from ~15% in FY2098.")
    assert "comparison_without_two_figures" in c("comparison", "The basic salary increased to ₹ 2,472,480 per month "
                                                                "with effect from April 1, 2099.")
    assert c("comparison", "Units were valued at NAV, or at ₹ 1 if the NAV is not available for 18 months.") == \
        ["comparison_without_comparison"]
    assert c("comparison", "Net profit rose from ₹3,776 crore to ₹4,210 crore.") == []
