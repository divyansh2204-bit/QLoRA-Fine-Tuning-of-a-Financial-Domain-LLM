#!/usr/bin/env python
"""Write the SYNTHETIC demonstration dataset (data/demo/demo_dataset.json) used by tests and smoke runs.

Everything here is invented for pipeline testing: a fictional "Demo Bank" with a fictional FY2099 report. It
contains no real financial facts and must never be mixed into training data for the real model.
"""
from __future__ import annotations

import json
from pathlib import Path

import _bootstrap  # noqa: F401

from finllm.schema import source_line
from finllm.splitting import ABSTENTION_RESPONSE
from finllm.validation import validate_record

BANNER = "SYNTHETIC TEST DOCUMENT - Demo Bank is fictional. "
SRC = {"doc_id": "demo_fy2099", "company": "Demo Bank", "financial_year": "FY2099", "fy_label": "2098-99",
       "filename": "demo_fy2099.pdf"}
PAGES = {
    1: BANNER + "Demo Bank's standalone net profit rose by 11.5% to ₹4,210 crore in FY 2098-99 from ₹3,776 crore "
                "in the previous year. Total deposits stood at ₹1,25,400 crore as on March 31, 2099.",
    2: BANNER + "The CASA ratio of Demo Bank was 41.2% at the end of FY 2098-99, compared with 43.0% a year earlier. "
                "Net interest margin was 3.85%.",
    3: BANNER + "Asset quality: gross NPA ratio improved to 1.9% from 2.4%, and net NPA ratio was 0.6%. "
                "The provision coverage ratio stood at 72.5%.",
    4: BANNER + "Schedule 3 - Deposits (₹ in thousands) Term deposits 85,61,20,450 Savings deposits 39,78,79,550. "
                "The capital adequacy ratio (CRAR) was 16.8% under Basel III.",
    5: BANNER + "Demo Bank opened 120 new branches during FY 2098-99, taking its network to 1,450 branches. "
                "Its employee headcount was 21,300.",
}
ITEMS = [
    ("fact_extraction", 1, "What was Demo Bank's standalone net profit for FY2098-99?",
     "Demo Bank's standalone net profit for FY 2098-99 was ₹4,210 crore, up 11.5% from ₹3,776 crore."),
    ("fact_extraction", 1, "What were Demo Bank's total deposits as on March 31, 2099?",
     "Total deposits were ₹1,25,400 crore as on March 31, 2099."),
    ("comparison", 2, "How did Demo Bank's CASA ratio change in FY2098-99?",
     "The CASA ratio decreased from 43.0% to 41.2% at the end of FY 2098-99."),
    ("comparison", 3, "How did Demo Bank's gross NPA ratio change in FY2098-99?",
     "The gross NPA ratio improved (decreased) from 2.4% to 1.9% in FY 2098-99."),
    ("unit_interpretation", 4, "In what unit does Demo Bank's FY2098-99 deposit schedule report term deposits?",
     "Term deposits are shown as 85,61,20,450 in a schedule stated in ₹ thousands (₹ in thousands)."),
    ("terminology", 3, "What is the provision coverage ratio, and what was Demo Bank's in FY2098-99?",
     "The provision coverage ratio is the share of non-performing loans that a bank has set aside provisions for. "
     "Demo Bank's provision coverage ratio stood at 72.5%."),
    ("terminology", 2, "What does net interest margin mean, and what NIM did Demo Bank report for FY2098-99?",
     "Net interest margin is net interest income expressed as a share of the bank's average interest-earning "
     "assets. Demo Bank reported a net interest margin of 3.85%."),
    ("summary", 5, "Summarise Demo Bank's branch network and staffing in FY2098-99.",
     "- Demo Bank opened 120 new branches during FY 2098-99.\n- Its network reached 1,450 branches.\n"
     "- Employee headcount was 21,300."),
    ("fact_extraction", 4, "What capital adequacy ratio did Demo Bank report for FY2098-99?",
     "Demo Bank's capital adequacy ratio (CRAR) was 16.8% under Basel III."),
    ("abstention", 5, "What was Demo Bank's standalone net profit for FY2098-99?", ABSTENTION_RESPONSE),
]


def main() -> None:
    recs = []
    for i, (cat, page, q, body) in enumerate(ITEMS):
        src = {**SRC, "page_start": page, "page_end": page, "pages": [page],
               "chunk_id": f"demo_fy2099|demo|c500|{page:05d}"}
        resp = body if cat == "abstention" else f"{body}\n\n{source_line(src)}"
        rec = {"id": f"demo_{i:03d}_{cat}", "instruction": q, "context": PAGES[page], "response": resp,
               "source": src, "task_category": cat, "term": None, "verification_status": "failed-check",
               "generation": {"method": "synthetic demo, written for pipeline tests"}, "synthetic": True}
        validate_record(rec)
        if rec["verification_status"] != "auto-checked":
            raise SystemExit(f"demo record {rec['id']} fails checks: {rec['checks']['failures']}")
        recs.append(rec)
    out = Path(_bootstrap.ROOT) / "data/demo/demo_dataset.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"description": "SYNTHETIC demonstration dataset for pipeline tests. Demo Bank and "
                                              "all figures are fictional.", "examples": recs},
                              ensure_ascii=False, indent=1))
    print(f"wrote {len(recs)} synthetic records -> {out}")


if __name__ == "__main__":
    main()
