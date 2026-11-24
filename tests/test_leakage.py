"""The leakage check must exclude benchmark evidence BEFORE generation — and must be shown to work."""
import json

import pytest

from conftest import ROOT, make_question
from finllm.io_utils import iter_jsonl
from finllm.leakage import LeakageIndex, containment, shingles
from finllm.numbers import digits_key, value_keys
from finllm.source_import import export_eligible_chunks, load_benchmark

GOLD_TEXT = ("Performance highlights. State Bank of India standalone net profit grew by 12.88% to ₹80,032 crore "
             "during the year, driven by higher net interest income and lower credit costs across segments.")


def index(**kw):
    qs = [make_question(), make_question("Q06", "hdfc_fy2024", 296, "effective July 1, 2023", nums=(),
                                         strings=[["july 1, 2023"]])]
    texts = {("sbi_fy2026", 18): GOLD_TEXT, ("hdfc_fy2024", 296): "The amalgamation became effective July 1, 2023."}
    return LeakageIndex.build(qs, texts, **kw)


def test_gold_page_excluded():
    assert "gold_page" in index().reasons("sbi_fy2026", [17, 18, 19], "unrelated text about branches")


def test_other_pages_eligible():
    assert index().reasons("sbi_fy2026", [40, 41], "The bank opened 1,200 new branches in rural areas.") == []


def test_near_duplicate_on_another_page_excluded():
    para = GOLD_TEXT.replace("Performance highlights. ", "") + " Additional unrelated words here."
    r = index().reasons("sbi_fy2026", [300], para)
    assert "near_duplicate" in r


def test_near_duplicate_in_next_years_report():
    assert "near_duplicate" in index().reasons("sbi_fy2027", [12], GOLD_TEXT)


def test_gold_quote_excluded():
    txt = "Elsewhere: standalone net  profit grew by 12.88% to ₹80,032 crore, the report says."
    assert "gold_quote" in index().reasons("sbi_fy2026", [5], txt)


def test_answer_figure_same_bank_excluded_other_bank_not():
    txt = "Profit after tax for the year was ₹80,032 crore."
    assert "answer_figure" in index().reasons("sbi_fy2025", [77], txt)
    assert "answer_figure" not in index().reasons("axis_fy2025", [77], txt)


def test_short_numbers_do_not_trigger():
    qs = [make_question(nums=(("8", "8.00"),))]
    lk = LeakageIndex.build(qs, {("sbi_fy2026", 18): "Dividend of ₹8.00 per share"})
    assert lk.reasons("sbi_fy2026", [99], "We had 8 committees.") == []


def test_answer_strings_excluded_same_bank():
    assert "answer_string" in index().reasons("hdfc_fy2025", [10], "with effect from July 1, 2023 the merger ...")


def test_missing_gold_text_is_an_error():
    with pytest.raises(ValueError):
        LeakageIndex.build([make_question()], {})


def test_containment_symmetric_max():
    a, b = shingles("a b c d e f g h"), shingles("a b c d e f g h i j k l m n o p")
    assert containment(a, b) == 1.0


def test_export_applies_exclusion(tmp_path):
    chunks = [
        {"chunk_id": "sbi_fy2026|m|c500|00001", "doc_id": "sbi_fy2026", "company": "State Bank of India",
         "financial_year": "FY2026", "fy_label": "2025-26", "filename": "sbi_fy2026.pdf", "page_start": 18,
         "page_end": 18, "pages": [18], "chunk_index": 1, "flags": [], "units": ["crore"], "text": GOLD_TEXT * 3},
        {"chunk_id": "sbi_fy2026|m|c500|00009", "doc_id": "sbi_fy2026", "company": "State Bank of India",
         "financial_year": "FY2026", "fy_label": "2025-26", "filename": "sbi_fy2026.pdf", "page_start": 60,
         "page_end": 61, "pages": [60, 61], "chunk_index": 9, "flags": [], "units": ["crore"],
         "text": ("Advances grew 12.1% to ₹42,10,000 crore while deposits rose to ₹55,00,000 crore. "
                  "The CASA ratio was 39.2% compared with 40.7% in the previous year. ") * 4},
    ]
    p = tmp_path / "c.jsonl"
    p.write_text("\n".join(json.dumps(c) for c in chunks))
    elig, rep = export_eligible_chunks(p, index(), min_chars=100)
    assert [c["chunk_id"] for c in elig] == ["sbi_fy2026|m|c500|00009"]
    assert rep["excluded_by_leakage_reason"]["gold_page"] == 1


# ---------------- real exported data (skipped if Phase A import has not been run) ----------------
ELIG = ROOT / "data/source/eligible_chunks.jsonl"
GOLD = ROOT / "data/source/gold_pages.jsonl"
PLAN = ROOT / "data/generation/generation_plan.jsonl"


@pytest.mark.realdata
@pytest.mark.skipif(not (ELIG.exists() and GOLD.exists()), reason="run scripts/import_rag_sources.py first")
def test_real_eligible_chunks_have_no_benchmark_leakage():
    qs = load_benchmark(ROOT / "data/benchmark/questions.json")
    gold = {(r["doc_id"], int(r["page"])): r["text"] for r in iter_jsonl(GOLD)}
    gold_pages = {(e["doc_id"], int(e["page"])) for q in qs for e in q["gold_evidence"]}
    assert gold_pages == set(gold), "every gold page text must have been exported"
    lk = LeakageIndex.build(qs, gold)
    n = 0
    for c in iter_jsonl(ELIG):
        n += 1
        assert not any((c["doc_id"], p) in gold_pages for p in c["pages"]), c["chunk_id"]
        assert lk.reasons(c["doc_id"], c["pages"], c["text"]) == [], c["chunk_id"]
    assert n > 1000


@pytest.mark.realdata
@pytest.mark.skipif(not PLAN.exists(), reason="run scripts/build_generation_plan.py first")
def test_real_plan_has_no_gold_answer_figures_for_same_bank():
    qs = load_benchmark(ROOT / "data/benchmark/questions.json")
    for p in iter_jsonl(PLAN):
        bank = p["doc_id"].split("_")[0]
        for q in qs:
            if not q["answerable"] or not any(e["doc_id"].startswith(bank + "_") for e in q["gold_evidence"]):
                continue
            for grp in q["required_numbers"]:
                for alt in grp:
                    k = digits_key(alt)
                    if sum(ch.isdigit() for ch in k) >= 3:          # same rule as LeakageIndex
                        assert k not in value_keys(p["text"]), (p["id"], alt)
