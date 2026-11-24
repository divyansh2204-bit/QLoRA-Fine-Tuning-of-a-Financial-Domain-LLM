"""Disclosed, minimal repair of teacher instructions (Phase C).

Only for records whose ONLY failures are `instruction_missing_bank` and/or `instruction_missing_fy`: the bank name
and financial year are taken from the record's own source metadata and prefixed to the instruction, e.g.

    "How did the retail loan book change year-over-year?"
 -> "For Axis Bank's FY2025 annual report, how did the retail loan book change year-over-year?"

The response is NEVER changed. Every repair is recorded (`repaired_fields`, `original_instruction`, `repair`), and
the record is then re-validated with ALL checks like any other record.
"""
from __future__ import annotations

from typing import Any

REPAIRABLE = {"instruction_missing_bank", "instruction_missing_fy"}
REPAIR_VERSION = "prefix-bank-fy-v1"
_LOWER_FIRST = {"what", "how", "which", "in", "did", "does", "do", "is", "was", "were", "who", "when", "why", "where",
                "describe", "summarise", "summarize", "provide", "explain", "give", "list", "according", "can",
                "under", "are", "has", "have", "by", "as", "on", "at", "from", "to", "with", "if", "will", "should",
                "could", "would", "the", "a", "an", "please", "outline", "identify", "state", "name"}


def is_repairable(failures: list[str]) -> bool:
    return bool(failures) and set(failures) <= REPAIRABLE


def repair_instruction(rec: dict[str, Any]) -> dict[str, Any]:
    src = rec["source"]
    ins = rec["instruction"].strip()
    first = ins.split(" ", 1)[0]
    if first.lower().strip("'\"") in _LOWER_FIRST:
        ins = ins[0].lower() + ins[1:]
    rec["original_instruction"] = rec["instruction"]
    rec["instruction"] = f"For {src['company']}'s {src['financial_year']} annual report, {ins}"
    rec["repaired_fields"] = sorted(set(rec.get("repaired_fields", [])) | {"instruction"})
    rec["repair"] = {"version": REPAIR_VERSION, "reason": sorted(set(rec["checks"]["failures"])),
                     "method": "bank name and financial year from the record's source metadata prefixed to the "
                               "instruction; response unchanged"}
    return rec
