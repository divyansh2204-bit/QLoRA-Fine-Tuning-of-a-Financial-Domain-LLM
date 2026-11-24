"""Dataset record schema shared by generation, validation, splitting, training and evaluation.

One record = one instruction-response pair grounded in exactly one source chunk (bank, FY, PDF pages).

Allowed ``verification_status`` values are deliberately limited to what an automatic pipeline can honestly
claim: ``auto-checked`` (passed every automatic check) or ``failed-check``. No record is ever labelled
"verified": nothing in this dataset was reviewed by a human.
"""
from __future__ import annotations

from typing import Any

TASK_CATEGORIES: dict[str, str] = {
    "fact_extraction": "One specific reported figure or fact (value, unit, basis, period) from the excerpt.",
    "comparison": "Two figures for different periods/segments printed in the excerpt, and the stated direction.",
    "unit_interpretation": "Which unit / basis (standalone vs consolidated, ₹ crore vs ₹ billion vs ₹ '000) a "
                           "reported figure uses, quoting the figure exactly.",
    "summary": "2-4 bullet points summarising the excerpt's key reported facts.",
    "terminology": "Explain a banking term used in the excerpt and give the value the excerpt reports for it.",
    "abstention": "A question the excerpt cannot answer; the correct response declines to answer from it "
                  "(derived programmatically by pairing a question with a different excerpt).",
}
TEACHER_CATEGORIES = [c for c in TASK_CATEGORIES if c != "abstention"]

VERIFICATION_STATUSES = {"auto-checked", "failed-check"}

REQUIRED_FIELDS = ["id", "instruction", "context", "response", "source", "task_category", "verification_status"]
REQUIRED_SOURCE_FIELDS = ["doc_id", "company", "financial_year", "fy_label", "filename", "page_start", "page_end",
                          "chunk_id"]

ABSTENTION_PREFIX = "The provided excerpt does not"


def page_ref(page_start: int, page_end: int) -> str:
    return f"PDF p. {page_start}" if page_start == page_end else f"PDF pp. {page_start}-{page_end}"


def source_line(source: dict[str, Any]) -> str:
    """Canonical citation line appended to every answerable response (built from metadata, never generated)."""
    return (f"Source: {source['company']} Annual Report {source['fy_label']}, "
            f"{page_ref(int(source['page_start']), int(source['page_end']))}")


def context_header(source: dict[str, Any]) -> str:
    return (f"{source['company']} — Annual Report {source['fy_label']} ({source['financial_year']}), "
            f"{page_ref(int(source['page_start']), int(source['page_end']))}")


def missing_fields(rec: dict[str, Any]) -> list[str]:
    """Names of required fields that are absent or empty (``context`` may be an empty string only for
    closed-book records, which this project does not generate, so it is required here)."""
    out = [f for f in REQUIRED_FIELDS if f not in rec or rec[f] in (None, "")]
    src = rec.get("source")
    if isinstance(src, dict):
        out += [f"source.{f}" for f in REQUIRED_SOURCE_FIELDS if src.get(f) in (None, "")]
    elif "source" not in out:
        out.append("source")
    return out
