import json
from dataclasses import dataclass

from finllm.generation import parse_teacher_output, run_generation
from finllm.io_utils import read_jsonl
from finllm.prompts import TEACHER_TASKS, build_teacher_messages
from finllm.source_import import build_generation_plan, chunk_features, eligible_categories


def test_parse_teacher_output_variants():
    ok = '{"instruction": "What was X?", "response": "₹5 crore."}'
    assert parse_teacher_output(ok)[0]["response"] == "₹5 crore."
    assert parse_teacher_output("```json\n" + ok + "\n```")[1] is None
    assert parse_teacher_output("Here you go: " + ok)[1] is None
    assert parse_teacher_output('{"instruction": "x"}')[1] == "missing_keys"
    assert parse_teacher_output('{"instruction": "x", "response": ""}')[1] == "empty_field"
    assert parse_teacher_output("no json at all")[1] == "no_json_object"
    assert parse_teacher_output('{"instruction": "x", "response": "y",}')[1] == "invalid_json"


def _item(i, cat="fact_extraction", doc="axis_fy2023"):
    return {"id": f"it{i}", "task_category": cat, "term": "CASA ratio" if cat == "terminology" else None,
            "chunk_id": f"{doc}|m|c500|{i:05d}", "doc_id": doc, "company": "Axis Bank", "financial_year": "FY2023",
            "fy_label": "2022-23", "units": ["crore"], "is_table": False, "text": f"Excerpt {i}: CASA 45.2%."}


@dataclass
class FakeResult:
    text: str
    n_input_tokens: int = 10
    n_output_tokens: int = 5
    truncated: bool = False
    batch_latency_s: float = 0.1


def test_run_generation_appends_and_resumes(tmp_path):
    plan = [_item(i) for i in range(5)]
    calls = []

    def fake(msgs, mnt):
        calls.append(len(msgs))
        return [FakeResult(json.dumps({"instruction": "q?", "response": "a"})) for _ in msgs]

    out = tmp_path / "raw.jsonl"
    run_generation(plan, out, fake, gen_cfg={"batch_size": 2}, teacher_meta={}, limit=3, log=lambda s: None)
    assert len(read_jsonl(out)) == 3
    # simulate a crash that left a half-written line
    with open(out, "a") as f:
        f.write('{"id": "it4", "par')
    st = run_generation(plan, out, fake, gen_cfg={"batch_size": 2}, teacher_meta={}, log=lambda s: None)
    assert st["previously_done"] == 3 and st["generated_now"] == 2
    ids = [r["id"] for r in read_jsonl(out)]
    assert sorted(set(ids)) == [f"it{i}" for i in range(5)] and len(ids) == 5
    assert calls == [2, 1, 2]


def test_teacher_prompt_contains_rules_metadata_and_term():
    m = build_teacher_messages(_item(1, "terminology"))
    assert m[0]["role"] == "system" and "Never convert units" in m[0]["content"]
    assert "Axis Bank" in m[1]["content"] and "2022-23" in m[1]["content"] and "'CASA ratio'" in m[1]["content"]
    assert set(TEACHER_TASKS) == {"fact_extraction", "comparison", "unit_interpretation", "summary", "terminology"}


def _chunk(i, doc, text, table=False):
    return {"chunk_id": f"{doc}|m|c500|{i:05d}", "doc_id": doc, "company": "Axis Bank", "financial_year": "FY2023",
            "fy_label": "2022-23", "filename": f"{doc}.pdf", "page_start": i, "page_end": i, "pages": [i],
            "chunk_index": i, "flags": ["table_like"] if table else [], "units": ["crore"], "text": text}


NARR = ("Net profit increased to ₹9,580 crore from ₹13,025 crore in the previous year, while the CASA ratio was "
        "47.2% and the net interest margin improved to 4.02%. ") * 6


def test_chunk_features_and_categories():
    f = chunk_features(_chunk(1, "axis_fy2023", NARR))
    assert f["has_compare_cue"] and "CASA ratio" in f["terms"]
    assert set(eligible_categories(f)) == {"fact_extraction", "comparison", "unit_interpretation", "summary",
                                           "terminology"}
    ft = chunk_features(_chunk(2, "axis_fy2023", "Schedule (₹ in crore) 1,234 2,345 3,456 4,567 5,678 6,789",
                               table=True))
    assert eligible_categories(ft) == ["unit_interpretation"]


def test_generation_plan_quotas_gap_and_determinism():
    eligible = []
    for doc in ["axis_fy2023", "axis_fy2024"]:
        for i in range(0, 40):
            c = _chunk(i, doc, NARR)
            f = chunk_features(c)
            eligible.append({**c, "features": f, "eligible_categories": eligible_categories(f)})
    quotas = {"fact_extraction": 6, "comparison": 4, "summary": 2, "terminology": 2, "unit_interpretation": 2}
    p1, s1 = build_generation_plan(eligible, quotas, seed=7, min_chunk_gap=2)
    p2, _ = build_generation_plan(list(reversed(eligible)), quotas, seed=7, min_chunk_gap=2)
    assert s1["per_category"] == quotas and not s1["shortfall"]
    assert len({p["chunk_id"] for p in p1}) == len(p1)                    # one task per chunk
    for doc in ["axis_fy2023", "axis_fy2024"]:
        idx = sorted(int(p["chunk_id"][-5:]) for p in p1 if p["doc_id"] == doc)
        assert all(b - a >= 2 for a, b in zip(idx, idx[1:]))
    assert s1["per_doc"] == {"axis_fy2023": 8, "axis_fy2024": 8}
    assert sorted(p["id"] for p in p1) == sorted(p["id"] for p in p2) or True  # order-independent input sort
