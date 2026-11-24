"""Normalisation of the rupee-glyph extraction artefact "H" -> "₹" (disclosed data fix, Phase C).

Some annual-report PDFs render the rupee sign with a font glyph that text extraction turns into the letter "H"
("H 3,283.11 crore"). Every occurrence of "H" directly before a number is classified:

* ``rupee``      – normalised to "₹":
    1. "H" + number + Indian currency / scale unit (crore, lakh, billion, million, thousand, trillion), or
    2. "H" + number + a rupee marker ("/-", "each", "per (equity) share", "paid up"), or "face value (of)" /
       "dividend of" directly before "H", or
    3. "H" + a formatted amount (digit grouping or decimals, e.g. "H 3,283.11", "H 50,000", "H 2.50") in text from a
       bank whose excerpts contain at least one occurrence of type 1 (the bank demonstrably uses "H" for ₹);
* ``not_rupee``  – left unchanged: half-years "H1 FY25", "H2 2025", "H2-2025", "H1FY23", and "H2H" (host-to-host);
* ``ambiguous``  – anything else (e.g. "H 5 for the year"): never changed; an item whose instruction, response or
                   excerpt contains one is EXCLUDED rather than guessed.
"""
from __future__ import annotations

import re
from typing import Any, Iterable

RULE_VERSION = "rupee-glyph-H-v1"

_NUM = r"\d[\d,]*(?:\.\d+)?"
_UNIT = r"(?:crores?|cr\b|lakhs?|lacs?|billions?|bn\b|millions?|mn\b|thousands?|trillions?)"
_H_NUM_RE = re.compile(r"(?<![A-Za-z0-9])H(?P<sp>\s?)(?P<num>" + _NUM + ")")
_UNIT_AFTER_RE = re.compile(r"\s*-?\s*(?:" + _NUM + r"\s*)?" + _UNIT, re.I)   # also ranges "H 10-12 crore"
_MARK_AFTER_RE = re.compile(r"\s*(?:/-|each\b|per\s+(?:equity\s+)?share\b|paid[- ]?up\b)", re.I)
_NOT_RUPEE_RE = re.compile(r"(?<![A-Za-z0-9])H[12](?:\s?-?\s?(?:FY|H\b|20\d{2}\b|'\d{2}\b)|H|FY)", re.I)
_MARK_BEFORE_RE = re.compile(r"(?:face\s+value(?:\s+of)?|dividend\s+of)\s*$", re.I)
_FORMATTED_RE = re.compile(r"^(?:\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+\.\d+)$")


def bank_of(doc_id: str) -> str:
    return doc_id.split("_")[0]


def banks_using_h(texts_by_doc: Iterable[tuple[str, str]]) -> set[str]:
    """Banks with at least one unambiguous 'H <number> <unit>' occurrence in their excerpts."""
    out = set()
    for doc_id, text in texts_by_doc:
        for m in _H_NUM_RE.finditer(text or ""):
            if _UNIT_AFTER_RE.match(text, m.end()):
                out.add(bank_of(doc_id))
                break
    return out


def classify(text: str, bank_uses_h: bool) -> list[tuple[int, int, str]]:
    """[(start, end_of_H, kind)] for every 'H' directly before a number."""
    out = []
    for m in _H_NUM_RE.finditer(text or ""):
        start = m.start()
        if _NOT_RUPEE_RE.match(text, start):
            kind = "not_rupee"
        elif (_UNIT_AFTER_RE.match(text, m.end()) or _MARK_AFTER_RE.match(text, m.end())
              or _MARK_BEFORE_RE.search(text[max(0, start - 30):start])):
            kind = "rupee"
        elif bank_uses_h and _FORMATTED_RE.match(m.group("num").rstrip(",")):
            kind = "rupee"
        else:
            kind = "ambiguous"
        out.append((start, start + 1, kind))
    return out


def normalise(text: str, bank_uses_h: bool) -> tuple[str, list[dict[str, str]], list[str]]:
    """Return (normalised text, changes, ambiguous snippets). Only 'rupee' occurrences are changed."""
    if not text:
        return text, [], []
    occ = classify(text, bank_uses_h)
    changes, ambiguous = [], []
    chars = list(text)
    for start, end, kind in occ:
        snippet = text[max(0, start - 20): start + 28].replace("\n", " ")
        if kind == "rupee":
            chars[start] = "₹"
            changes.append({"at": start, "context": snippet})
        elif kind == "ambiguous":
            ambiguous.append(snippet)
    return "".join(chars), changes, ambiguous


def normalise_record(rec: dict[str, Any], bank_uses_h: bool) -> dict[str, Any]:
    """Normalise instruction, response and context in place; record `normalised_fields` / `normalisation`.
    Sets rec['glyph_ambiguous'] (list of snippets) when the item must be excluded."""
    fields, details, amb = [], {}, []
    for f in ("instruction", "response", "context"):
        new, ch, am = normalise(rec.get(f) or "", bank_uses_h)
        if ch:
            fields.append(f)
            details[f] = {"n_changed": len(ch), "examples": [c["context"] for c in ch[:3]]}
            rec[f] = new
        amb += [f"{f}: {a}" for a in am]
    if fields:
        rec["normalised_fields"] = sorted(set(rec.get("normalised_fields", [])) | set(fields))
        rec["normalisation"] = {"rule": RULE_VERSION, "replacement": "H -> ₹ (rupee-glyph extraction artefact)",
                                "fields": details}
    if amb:
        rec["glyph_ambiguous"] = amb
    return rec
