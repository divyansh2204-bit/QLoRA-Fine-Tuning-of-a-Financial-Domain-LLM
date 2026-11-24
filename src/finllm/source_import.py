"""Import interface for source documents, and candidate selection for teacher generation.

Default source: the read-only RAG project (``~/Desktop/bank-annual-report-rag``), whose chunk export is a JSONL
file with one chunk per line and full metadata (doc_id, company, financial_year, fy_label, filename,
page_start/page_end/pages, flags, units, text). ANY corpus can be imported if it is converted to that format
(see docs/ARCHITECTURE.md, "Dataset import interface"); the RAG project is not needed at training time.
"""
from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .io_utils import iter_jsonl
from .leakage import LeakageIndex
from .numbers import declared_units, extract_mentions

CHUNK_REQUIRED = ["chunk_id", "doc_id", "company", "financial_year", "fy_label", "filename",
                  "page_start", "page_end", "pages", "text"]
BAD_FLAGS = {"low_text", "empty_text", "image_only", "garbled_glyphs"}

# Banking terms for the terminology task (regex -> canonical term shown to the teacher)
GLOSSARY: dict[str, str] = {
    r"\bCASA\b": "CASA ratio",
    r"net interest margin|\bNIM\b": "net interest margin (NIM)",
    r"gross NPA|\bGNPA\b|gross non-performing": "gross NPA ratio",
    r"net NPA|\bNNPA\b": "net NPA ratio",
    r"provision(?:ing)? coverage ratio|\bPCR\b": "provision coverage ratio (PCR)",
    r"capital adequacy|\bCRAR\b|\bCAR\b": "capital adequacy ratio (CRAR)",
    r"\bCET\s?-?1\b|common equity tier": "Common Equity Tier 1 (CET1) ratio",
    r"liquidity coverage ratio|\bLCR\b": "liquidity coverage ratio (LCR)",
    r"net stable funding|\bNSFR\b": "net stable funding ratio (NSFR)",
    r"return on (?:average )?assets|\bRoAA?\b": "return on assets (RoA)",
    r"return on (?:average )?equity|\bRoAE?\b|\bRoE\b": "return on equity (RoE)",
    r"cost[- ]to[- ]income": "cost-to-income ratio",
    r"credit cost": "credit cost",
    r"priority sector": "priority sector lending",
    r"slippage": "slippages",
    r"special mention account|\bSMA\b": "special mention accounts (SMA)",
    r"leverage ratio": "leverage ratio",
    r"risk[- ]weighted assets|\bRWA\b": "risk-weighted assets (RWA)",
    r"net interest income|\bNII\b": "net interest income (NII)",
    r"operating profit": "operating profit",
    r"earnings per share|\bEPS\b": "earnings per share (EPS)",
    r"book value per share": "book value per share",
    r"fee income": "fee income",
    r"\bMSME\b": "MSME lending",
}
_GLOSSARY_RE = [(re.compile(p, re.I), t) for p, t in GLOSSARY.items()]
_COMPARE_RE = re.compile(r"\b(increase[ds]?|decrease[ds]?|grew|growth|declin\w+|rose|fell|improv\w+|compared|"
                         r"from\b.{0,40}\bto\b|y-o-y|year[- ]on[- ]year|previous year|over the year)\b", re.I | re.S)
_COVER_LETTER_RE = re.compile(r"Dear Sir|Scrip Code|NSE Symbol|Listing Regulations|Stock Exchange", re.I)


def validate_chunk_record(c: dict[str, Any]) -> list[str]:
    errs = [f for f in CHUNK_REQUIRED if c.get(f) in (None, "")]
    if not errs and not (int(c["page_start"]) <= int(c["page_end"])):
        errs.append("page_start>page_end")
    return errs


def load_benchmark(path: str | Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    return d["questions"] if isinstance(d, dict) else d


def gold_page_keys(questions: list[dict[str, Any]]) -> set[tuple[str, int]]:
    return {(ev["doc_id"], int(ev["page"])) for q in questions for ev in q.get("gold_evidence", [])}


def load_page_texts(pages_jsonl: str | Path, wanted: set[tuple[str, int]]) -> dict[tuple[str, int], str]:
    out = {}
    for r in iter_jsonl(pages_jsonl):
        k = (r["doc_id"], int(r["page"]))
        if k in wanted:
            out[k] = r.get("text", "")
    return out


def chunk_features(c: dict[str, Any]) -> dict[str, Any]:
    text = c["text"]
    ments = [m for m in extract_mentions(text, strip_bullets=False, drop_source_line=False) if m.kind == "value"]
    with_unit = [m for m in ments if m.unit or m.currency]
    terms = sorted({t for rx, t in _GLOSSARY_RE if rx.search(text)})
    flags = set(c.get("flags") or [])
    return {
        "n_chars": len(text), "n_words": len(text.split()), "n_numbers": len(ments),
        "n_numbers_with_unit": len(with_unit), "is_table": "table_like" in flags,
        "has_compare_cue": bool(_COMPARE_RE.search(text)), "terms": terms,
        "declared_units": sorted(declared_units(text) - {"percent"}),
        "cover_letter": bool(_COVER_LETTER_RE.search(text[:1500])) and int(c["page_start"]) <= 3,
        "bad_flags": sorted(flags & BAD_FLAGS),
    }


def eligible_categories(f: dict[str, Any]) -> list[str]:
    cats = []
    if f["is_table"]:
        if (f["n_numbers_with_unit"] >= 1 or f["declared_units"]) and f["n_numbers"] >= 6:
            cats.append("unit_interpretation")
        return cats
    if f["n_numbers_with_unit"] >= 2:
        cats.append("fact_extraction")
        if f["has_compare_cue"]:
            cats.append("comparison")
        cats.append("unit_interpretation")
    if f["n_words"] >= 150 and f["n_numbers_with_unit"] >= 1:
        cats.append("summary")
    if f["terms"] and f["n_numbers"] >= 1:
        cats.append("terminology")
    return cats


def export_eligible_chunks(chunks_path: str | Path, leak: LeakageIndex, *, min_chars: int = 400
                           ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Read all chunks, apply leakage exclusion and quality filters. Returns (eligible, report)."""
    eligible: list[dict[str, Any]] = []
    reasons_count: Counter = Counter()
    quality: Counter = Counter()
    excluded_examples: dict[str, list[str]] = defaultdict(list)
    n_total = 0
    schema_errors = 0
    per_doc = Counter()
    for c in iter_jsonl(chunks_path):
        n_total += 1
        if validate_chunk_record(c):
            schema_errors += 1
            continue
        reasons = leak.reasons(c["doc_id"], c["pages"], c["text"])
        if reasons:
            for r in set(reasons):
                reasons_count[r] += 1
                if len(excluded_examples[r]) < 25:
                    excluded_examples[r].append(c["chunk_id"])
            continue
        f = chunk_features(c)
        if f["bad_flags"]:
            quality["bad_flags"] += 1
            continue
        if f["cover_letter"]:
            quality["cover_letter"] += 1
            continue
        if f["n_chars"] < min_chars:
            quality["too_short"] += 1
            continue
        cats = eligible_categories(f)
        if not cats:
            quality["no_eligible_task"] += 1
            continue
        keep = {k: c[k] for k in CHUNK_REQUIRED + ["chunk_index", "flags", "units", "basis_hints"] if k in c}
        keep.update({"features": f, "eligible_categories": cats})
        eligible.append(keep)
        per_doc[c["doc_id"]] += 1
    report = {
        "chunks_total": n_total,
        "schema_errors": schema_errors,
        "excluded_by_leakage_reason": dict(reasons_count),
        "excluded_quality": dict(quality),
        "eligible": len(eligible),
        "eligible_per_doc": dict(sorted(per_doc.items())),
        "excluded_examples": dict(excluded_examples),
        "leakage_rules": {"near_dup_threshold": leak.near_dup_threshold, "shingle_n": leak.shingle_n,
                          "min_answer_digits": leak.min_answer_digits, "n_gold_pages": len(leak.gold_pages)},
    }
    return eligible, report


def build_generation_plan(eligible: list[dict[str, Any]], quotas: dict[str, int], *, seed: int = 42,
                          min_chunk_gap: int = 2) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Choose candidate chunks and a task category for each, stratified over documents.

    * Each document gets an (almost) equal share of every category's quota.
    * Selected chunks of a document are at least ``min_chunk_gap`` chunk indices apart, so that overlapping
      windows of the same text are not both used.
    * The scarcest categories are filled first so that they are not starved by the common ones.
    """
    rng = random.Random(seed)
    by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in eligible:
        by_doc[c["doc_id"]].append(c)
    docs = sorted(by_doc)
    for d in docs:
        rng.shuffle(by_doc[d])
    avail = Counter(cat for c in eligible for cat in c["eligible_categories"])
    order = sorted(quotas, key=lambda k: avail.get(k, 0) / max(quotas[k], 1))
    used_idx: dict[str, list[int]] = defaultdict(list)
    used_ids: set[str] = set()
    plan: list[dict[str, Any]] = []
    shortfall: dict[str, int] = {}

    def ok_gap(c):
        idx = int(c.get("chunk_index", -10**6))
        return all(abs(idx - j) >= min_chunk_gap for j in used_idx[c["doc_id"]])

    for cat in order:
        target = quotas[cat]
        base, extra = divmod(target, len(docs))
        doc_targets = {d: base + (1 if i < extra else 0) for i, d in enumerate(docs)}
        got = Counter()
        # pass 1: equal share per document; pass 2: top up from documents with spare chunks
        for pass_no in (1, 2):
            for d in docs:
                for c in by_doc[d]:
                    if sum(got.values()) >= target:
                        break
                    if pass_no == 1 and got[d] >= doc_targets[d]:
                        break
                    if c["chunk_id"] in used_ids or cat not in c["eligible_categories"] or not ok_gap(c):
                        continue
                    term = None
                    if cat == "terminology":
                        term = c["features"]["terms"][rng.randrange(len(c["features"]["terms"]))]
                    plan.append(_plan_item(c, cat, term))
                    used_ids.add(c["chunk_id"])
                    used_idx[d].append(int(c.get("chunk_index", -10**6)))
                    got[d] += 1
        if sum(got.values()) < target:
            shortfall[cat] = target - sum(got.values())
    plan.sort(key=lambda r: r["id"])
    stats = {"n_items": len(plan), "per_category": dict(Counter(p["task_category"] for p in plan)),
             "per_doc": dict(sorted(Counter(p["doc_id"] for p in plan).items())), "shortfall": shortfall,
             "seed": seed, "min_chunk_gap": min_chunk_gap, "quotas": quotas}
    return plan, stats


def _plan_item(c: dict[str, Any], cat: str, term: str | None) -> dict[str, Any]:
    f = c["features"]
    return {
        "id": f"{c['chunk_id'].replace('|', '_')}__{cat}",
        "task_category": cat, "term": term,
        "chunk_id": c["chunk_id"], "doc_id": c["doc_id"], "company": c["company"],
        "financial_year": c["financial_year"], "fy_label": c["fy_label"], "filename": c["filename"],
        "page_start": c["page_start"], "page_end": c["page_end"], "pages": c["pages"],
        "units": c.get("units") or [], "basis_hints": c.get("basis_hints") or [], "is_table": f["is_table"],
        "text": c["text"],
    }
