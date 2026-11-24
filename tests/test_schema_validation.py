import copy

import pytest

from finllm.schema import REQUIRED_FIELDS, VERIFICATION_STATUSES, missing_fields, source_line
from finllm.validation import build_record, check_format, response_body, validate_record


def test_demo_dataset_is_synthetic_and_passes(demo):
    assert len(demo) >= 10
    for r in demo:
        assert r["synthetic"] is True and "SYNTHETIC TEST DOCUMENT" in r["context"]
        validate_record(r)
        assert r["verification_status"] == "auto-checked", (r["id"], r["checks"])


def test_only_honest_statuses_exist():
    assert VERIFICATION_STATUSES == {"auto-checked", "failed-check"}
    assert "verified" not in VERIFICATION_STATUSES


@pytest.mark.parametrize("field", REQUIRED_FIELDS)
def test_missing_fields_detected(demo, field):
    r = demo[0]
    r[field] = ""
    assert field in missing_fields(r)
    validate_record(r)
    assert r["verification_status"] == "failed-check"


def test_missing_source_subfield(demo):
    r = demo[0]
    del r["source"]["page_start"]
    assert "source.page_start" in missing_fields(r)


def _with_body(r, body):
    r = copy.deepcopy(r)
    r["response"] = f"{body}\n\n{source_line(r['source'])}"
    return r


@pytest.mark.parametrize("body,err", [
    ("Sure! Demo Bank's net profit was ₹4,210 crore.", "chat_or_json_artefact"),
    ('{"instruction": "x", "response": "y"}', "chat_or_json_artefact"),
    ("Net profit was ₹4,210 crore (page 1).", "self_added_citation"),
    ("The excerpt does not contain this figure for the year.", "teacher_declined"),
    ("ok", "response_length"),
])
def test_format_errors(demo, body, err):
    assert err in check_format(_with_body(demo[0], body))


def test_wrong_or_missing_source_line(demo):
    r = copy.deepcopy(demo[0])
    r["response"] = response_body(r["response"])
    assert "source_line_missing_or_wrong" in check_format(r)
    r["response"] += "\n\nSource: Demo Bank Annual Report 2098-99, PDF p. 99"
    assert "source_line_missing_or_wrong" in check_format(r)


def test_instruction_must_name_bank_and_fy(demo):
    r = copy.deepcopy(demo[0])
    r["instruction"] = "What was the standalone net profit?"
    errs = check_format(r)
    assert "instruction_missing_bank" in errs and "instruction_missing_fy" in errs
    r["instruction"] = "What was the net profit stated in the excerpt for Demo Bank in FY2098-99?"
    assert "instruction_refers_to_excerpt" in check_format(r)


def test_summary_needs_2_to_4_bullets(demo):
    r = next(x for x in demo if x["task_category"] == "summary")
    bad = _with_body(r, "Demo Bank opened 120 new branches during FY 2098-99 and had 1,450 branches.")
    assert "summary_bullets" in check_format(bad)


def test_unsupported_number_fails_validation(demo):
    r = _with_body(demo[0], "Demo Bank's standalone net profit for FY 2098-99 was ₹4,300 crore.")
    validate_record(r)
    assert r["verification_status"] == "failed-check"
    assert "response_number_not_grounded" in r["checks"]["failures"]


def test_unit_mismatch_fails_validation(demo):
    r = _with_body(demo[0], "Demo Bank's standalone net profit for FY 2098-99 was ₹4,210 billion.")
    validate_record(r)
    assert "response_number_not_grounded" in r["checks"]["failures"]


def test_build_record_from_teacher_output(demo):
    d = demo[0]
    plan_item = {**d["source"], "id": "p1", "text": d["context"], "task_category": "fact_extraction", "term": None}
    gen = {"parsed": {"instruction": d["instruction"], "response": response_body(d["response"])},
           "parse_error": None, "truncated": False, "teacher": {"model": "t"}, "prompt_version": "v"}
    rec = validate_record(build_record(plan_item, gen))
    assert rec["verification_status"] == "auto-checked", rec["checks"]
    assert rec["response"].endswith(source_line(rec["source"]))


def test_parse_failure_and_truncation_fail(demo):
    d = demo[0]
    plan_item = {**d["source"], "id": "p1", "text": d["context"], "task_category": "fact_extraction"}
    rec = validate_record(build_record(plan_item, {"parsed": None, "parse_error": "invalid_json"}))
    assert rec["verification_status"] == "failed-check"
    gen = {"parsed": {"instruction": d["instruction"], "response": response_body(d["response"])},
           "parse_error": None, "truncated": True}
    rec = validate_record(build_record(plan_item, gen))
    assert "parse:truncated" in rec["checks"]["failures"]


def test_context_must_equal_source_chunk(demo):
    r = demo[0]
    texts = {r["source"]["chunk_id"]: r["context"] + " changed"}
    validate_record(r, chunk_texts=texts)
    assert "context_differs_from_chunk" in r["checks"]["failures"]


def test_instruction_about_this_part_is_not_self_contained(demo):
    r = copy.deepcopy(demo[0])
    r["instruction"] = "What are the key reported facts in this part of Demo Bank's annual report for FY2099?"
    assert "instruction_refers_to_excerpt" in check_format(r)
