"""Phase C dry run on the REAL generation plan with a deterministic MOCK teacher (extractive, no model).

It proves that build_dataset.py runs end-to-end (validation, dedup, abstention, document-level split, overlap and
leakage checks) before any GPU time is spent. The mock's outputs are test data only and are never kept.
"""
import json
import re
import subprocess
import sys

import pytest

from conftest import ROOT
from finllm.io_utils import read_jsonl, write_jsonl

PLAN = ROOT / "data/generation/generation_plan.jsonl"


def mock_teacher(p):
    sents = re.split(r"(?<=[.;])\s+", p["text"].replace("\n", " "))
    s = next((x for x in sents if re.search(r"\d[\d,.]*\s*(crore|%|billion)", x) and 40 < len(x) < 300), None)
    bank = p["company"]
    resp = s.strip() if s else "No figure."
    if p["task_category"] == "summary" and s:
        resp = f"- {s.strip()}\n- {bank} reported this in its annual report."
    return {"instruction": f"What did {bank} report on item {p['chunk_id'][-5:]} in FY{p['fy_label']}?",
            "response": resp}


@pytest.mark.realdata
@pytest.mark.slow
@pytest.mark.skipif(not PLAN.exists(), reason="run Phase A data steps first")
def test_build_dataset_end_to_end_with_mock_teacher(tmp_path):
    plan = read_jsonl(PLAN)
    raw = tmp_path / "raw.jsonl"
    write_jsonl(raw, [{"id": p["id"], "parsed": mock_teacher(p), "parse_error": None, "truncated": False,
                       "raw_output": "", "teacher": {"model": "MOCK"}, "prompt_version": "mock"} for p in plan])
    r = subprocess.run([sys.executable, str(ROOT / "scripts/build_dataset.py"), "--raw", str(raw),
                        "--out-dir", str(tmp_path / "ds"), "--report-dir", str(tmp_path / "rep"), "--min-final", "0"],
                       capture_output=True, text=True, timeout=900, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-3000:]
    rep = json.loads((tmp_path / "rep/dataset_report.json").read_text())
    assert rep["generated_candidates"] == len(plan)
    assert rep["split_overlap"]["clean"]
    splits = {s: read_jsonl(tmp_path / f"ds/{s}.jsonl") for s in ("train", "validation", "test")}
    assert sum(map(len, splits.values())) == rep["final"] > 0
    docs = {s: {x["source"]["doc_id"] for x in v} for s, v in splits.items()}
    assert docs["validation"] <= {"hdfc_fy2023", "icici_fy2024"} and docs["test"] <= {"axis_fy2025", "kotak_fy2024"}
    assert not (docs["train"] & (docs["validation"] | docs["test"]))
    for v in splits.values():
        for x in v:
            assert x["verification_status"] == "auto-checked" and not x["checks"]["failures"]
    allc = read_jsonl(tmp_path / "ds/all_candidates.jsonl")
    assert {x["verification_status"] for x in allc} <= {"auto-checked", "failed-check"}


@pytest.mark.realdata
@pytest.mark.slow
@pytest.mark.skipif(not PLAN.exists(), reason="run Phase A data steps first")
def test_below_minimum_writes_no_splits_and_later_raw_file_wins(tmp_path):
    plan = read_jsonl(PLAN)
    r1, r2 = tmp_path / "r1.jsonl", tmp_path / "r2.jsonl"
    rows = [{"id": p["id"], "parsed": mock_teacher(p), "parse_error": None, "truncated": False, "raw_output": "",
             "teacher": {"model": "MOCK"}, "prompt_version": "gen-v1"} for p in plan]
    write_jsonl(r1, rows)
    write_jsonl(r2, [{**rows[0], "parsed": None, "parse_error": "invalid_json", "prompt_version": "gen-v2"}])
    r = subprocess.run([sys.executable, str(ROOT / "scripts/build_dataset.py"), "--raw", str(r1), str(r2),
                        "--out-dir", str(tmp_path / "ds"), "--report-dir", str(tmp_path / "rep"),
                        "--min-final", "100000"], capture_output=True, text=True, timeout=900, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-3000:]
    rep = json.loads((tmp_path / "rep/dataset_report.json").read_text())
    assert rep["final"] is None and not rep["teacher_target_met"]
    assert not (tmp_path / "ds/train.jsonl").exists()                    # no splits -> no training zip possible
    first = next(x for x in read_jsonl(tmp_path / "ds/all_candidates.jsonl") if x["id"] == rows[0]["id"])
    assert first["generation"]["prompt_version"] == "gen-v2" and first["verification_status"] == "failed-check"
    assert sum(rep["removal_waterfall"].values()) + rep["teacher_records_auto_checked"] == len(plan)
