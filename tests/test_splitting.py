import copy

import pytest

from finllm.splitting import (ABSTENTION_RESPONSE, assign_split, cap_examples, derive_abstention_examples,
                              split_records)
from finllm.validation import find_duplicates, split_overlap_report, validate_record


def rec(i, doc, instr="What was X's net profit in FY2023-24?", ctx="context text " * 20, cat="fact_extraction"):
    return {"id": f"r{i:03d}", "instruction": instr, "context": ctx, "response": "Net profit was ₹1 crore.",
            "task_category": cat, "verification_status": "auto-checked",
            "source": {"doc_id": doc, "chunk_id": f"{doc}|c|{i}", "page_start": i, "page_end": i, "pages": [i]}}


def test_assign_split_and_conflict():
    assert assign_split("a", ["b"], ["c"]) == "train"
    assert assign_split("b", ["b"], ["c"]) == "validation"
    assert assign_split("c", ["b"], ["c"]) == "test"
    with pytest.raises(ValueError):
        assign_split("a", ["x"], ["x"])


def test_document_level_split_is_deterministic():
    rs = [rec(i, d, instr=f"q{i} about something different {i}?", ctx=f"unique context {i} " * 10)
          for i, d in enumerate(["a", "a", "b", "c", "c", "d"])]
    s1 = split_records(copy.deepcopy(rs), ["b"], ["c"])
    s2 = split_records(list(reversed(copy.deepcopy(rs))), ["b"], ["c"])
    assert [r["id"] for r in s1["train"]] == [r["id"] for r in s2["train"]]
    docs = {k: {r["source"]["doc_id"] for r in v} for k, v in s1.items()}
    assert docs == {"train": {"a", "d"}, "validation": {"b"}, "test": {"c"}}
    assert split_overlap_report(s1)["clean"]


def test_overlap_report_detects_shared_chunk_and_near_duplicates():
    a = rec(1, "a", ctx="the same long context about deposits and advances " * 5)
    b = copy.deepcopy(a)
    b["id"] = "r999"
    b["source"]["doc_id"] = "b"
    rep = split_overlap_report({"train": [a], "test": [b]})
    assert not rep["clean"]
    assert rep["shared_chunks"]["train|test"] == [a["source"]["chunk_id"]]
    assert rep["shared_instructions"]["train|test"] == 1
    assert rep["near_duplicates"]["train|test"] == [("r001", "r999")]


def test_duplicate_and_near_duplicate_instructions():
    rs = [rec(1, "a", "What was Axis Bank's net profit in FY2023-24?"),
          rec(2, "a", "what was axis bank's net profit in fy2023-24 ?"),
          rec(3, "a", "What was Axis Bank's net profit in FY2023-24 exactly?"),
          rec(4, "a", "How many branches did Axis Bank have in FY2023-24?")]
    d = find_duplicates(rs, near_threshold=0.6)
    assert d["r002"] == "r001" and d["r003"] == "r001" and "r004" not in d


def test_derived_abstention_uses_non_answering_excerpt(demo):
    a = next(r for r in demo if r["id"].startswith("demo_000"))
    pool = [{**a["source"], "chunk_id": f"demo_fy2099|demo|c500|{p:05d}", "page_start": p, "page_end": p,
             "pages": [p], "text": t} for p, t in [(9, "Branches: 1,450. Employees 21,300."),
                                                    (12, "Net profit ₹4,210 crore was reported."),
                                                    (2, "Far but not far enough: CASA 41.2%")]]
    out = derive_abstention_examples([a], pool, 5, seed=1)
    assert len(out) == 1
    ab = out[0]
    assert ab["source"]["page_start"] == 9            # page 12 contains the answer figure, page 2 is too close
    assert ab["response"] == ABSTENTION_RESPONSE and ab["instruction"] == a["instruction"]
    validate_record(ab)
    assert ab["verification_status"] == "auto-checked", ab["checks"]


def test_cap_examples_deterministic_and_proportional():
    rs = [rec(i, "a", cat="fact_extraction" if i % 4 else "summary") for i in range(40)]
    c1, c2 = cap_examples(rs, 20, seed=3), cap_examples(list(reversed(rs)), 20, seed=3)
    assert [r["id"] for r in c1] == [r["id"] for r in c2] and len(c1) == 20
    assert sum(r["task_category"] == "summary" for r in c1) == 5
    assert cap_examples(rs, 100) == rs
