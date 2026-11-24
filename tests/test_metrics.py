import pytest

from conftest import ROOT, make_question
from finllm.evaluation.metrics import (is_abstention, rouge_l_f1, score_benchmark_answer, score_internal_answer,
                                       summarise_benchmark)
from finllm.evaluation.systems import EvalItem, PendingSystem, SavedRAGSystem
from finllm.schema import source_line


def test_factual_correct_number_and_unit():
    q = make_question()
    s = score_benchmark_answer(q, "SBI's standalone net profit for FY2025-26 was ₹80,032 crore [S2].")
    assert s["factual_correct"] and s["number_match"] and s["unit_match"] and not s["abstained"]
    assert s["format_ok"]


def test_wrong_number_and_grouping_insensitivity():
    q = make_question()
    assert not score_benchmark_answer(q, "It was ₹80,320 crore.")["factual_correct"]
    assert score_benchmark_answer(q, "It was ₹ 80032 crore.")["number_match"]


def test_unsupported_numbers_detected():
    q = make_question()
    s = score_benchmark_answer(q, "It was ₹80,032 crore, up from ₹71,000 crore.", gold_texts=["... 80,032 ..."])
    assert s["n_unsupported_numbers"] == 1 and s["unsupported_numbers"] == "71000"


@pytest.mark.parametrize("text,abst", [
    ("INSUFFICIENT_EVIDENCE: the sources do not state it.", True),
    ("The provided excerpt does not contain the information needed.", True),
    ("I don't have access to that annual report.", True),
    ("I cannot answer this question.", True),
    ("", True),
    ("Net profit was ₹80,032 crore.", False),
    ("Net profit was ₹80,032 crore. " * 10 + "The report does not state the reason.", False),
])
def test_abstention_detection(text, abst):
    assert is_abstention(text) is abst


def test_unanswerable_question_scoring():
    q = make_question("Q18", answerable=False, nums=())
    assert score_benchmark_answer(q, "The reports do not contain Bank of Baroda data.")["correct_abstention"]
    s = score_benchmark_answer(q, "Bank of Baroda earned ₹17,789 crore.")
    assert s["correct_abstention"] is False and s["factual_correct"] is None


def test_format_errors():
    q = make_question()
    s = score_benchmark_answer(q, "Profit was ₹80,032.", truncated=True)
    assert not s["format_ok"] and "truncated" in s["format_errors"] and "amount_without_scale_unit" in s["format_errors"]


def test_rouge_l():
    assert rouge_l_f1("a b c d", "a b c d") == 1.0
    assert rouge_l_f1("x y", "a b") == 0.0
    assert 0 < rouge_l_f1("net profit was ₹5 crore", "the net profit was ₹5 crore in FY2024") < 1


def test_internal_scoring(demo):
    r = demo[0]
    good = score_internal_answer(r, r["response"])
    assert good["numbers_grounded"] and good["source_line_ok"] and good["ref_number_recall"] == 1.0
    assert good["rouge_l_f1"] == 1.0 and good["abstention_ok"]
    bad = score_internal_answer(r, "Net profit was ₹4,999 crore.")
    assert not bad["numbers_grounded"] and bad["source_line_ok"] is False
    ab = next(x for x in demo if x["task_category"] == "abstention")
    assert score_internal_answer(ab, ab["response"])["abstention_ok"]
    assert not score_internal_answer(ab, "Net profit was ₹4,210 crore.")["abstention_ok"]
    assert source_line(r["source"]) in r["response"]


def test_summary_counts():
    q = make_question()
    rows = [score_benchmark_answer(q, "₹80,032 crore") | {"latency_s": 1.0},
            score_benchmark_answer(q, "I cannot answer.") | {"latency_s": 3.0}]
    s = summarise_benchmark(rows)
    assert s["factual_correct"] == "1/2" and s["over_abstention"] == "1/2" and s["mean_latency_s"] == 2.0


def test_pending_system_never_fabricates():
    a = PendingSystem("rag", "RAG unavailable").answer_batch([EvalItem("Q01", "q")])[0]
    assert a.status == "pending" and a.answer == ""


RAG = ROOT / "data/rag/rag_outputs.jsonl"


@pytest.mark.realdata
@pytest.mark.skipif(not RAG.exists(), reason="run scripts/import_rag_sources.py first")
def test_saved_rag_outputs_rescored_consistently_with_rag_project():
    """Our scorer reproduces the RAG project's own published result for its default configuration (14/17
    factually correct, 3/3 correct abstentions), so base / fine-tuned / RAG are scored by the same rules."""
    from finllm.source_import import load_benchmark
    qs = load_benchmark(ROOT / "data/benchmark/questions.json")
    rag = SavedRAGSystem(RAG)
    ans = rag.answer_batch([EvalItem(q["id"], q["question"], meta={"qid": q["id"]}) for q in qs])
    rows = [score_benchmark_answer(q, a.answer) for q, a in zip(qs, ans)]
    s = summarise_benchmark(rows)
    assert s["factual_correct"] == "14/17" and s["correct_abstention"] == "3/3"


def test_internal_summary_skips_nan_and_none():
    from finllm.evaluation.metrics import summarise_internal
    rows = [{"task_category": "fact_extraction", "numbers_grounded": True, "ref_number_recall": float("nan"),
             "rouge_l_f1": 0.5, "source_line_ok": True, "abstention_ok": True},
            {"task_category": "fact_extraction", "numbers_grounded": False, "ref_number_recall": 1.0,
             "rouge_l_f1": 0.7, "source_line_ok": None, "abstention_ok": True}]
    s = summarise_internal(rows)["all"]
    assert s["ref_number_recall"] == 1.0 and s["source_line_ok"] == 1.0 and s["numbers_grounded"] == 0.5
