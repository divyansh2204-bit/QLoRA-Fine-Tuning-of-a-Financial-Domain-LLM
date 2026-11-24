"""Dataset validation: per-record checks and dataset-level checks (duplicates, leakage, split overlap).

Per-record checks (a record failing ANY check gets verification_status = "failed-check"):
  parse        – teacher output was a JSON object with instruction + response, not truncated
  fields       – every required field present and non-empty (schema.REQUIRED_FIELDS)
  format       – response length/shape, no chat artefacts, no self-added citations, bullets for summaries,
                 instruction self-contained (no "the excerpt"), names the bank and a financial year
  numbers      – every number in the response (and in the instruction) occurs in the source chunk with the same
                 unit (numbers.check_grounding)
  source       – source reference complete and consistent with the chunk (doc, pages, chunk text)
  leakage      – context/response do not touch benchmark gold pages, quotes or answer figures
  quality      – (Phase C) metric asked = metric answered, no comparison/trend claim the source does not state,
                 no target/plan reported as an actual value, comparisons contain two figures (finllm.quality)
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any

from .leakage import LeakageIndex, jaccard, norm_ws, shingles
from .numbers import check_grounding, extract_mentions, fy_keys
from .quality import quality_failures
from .schema import (ABSTENTION_PREFIX, TASK_CATEGORIES, VERIFICATION_STATUSES, missing_fields, page_ref,
                     source_line)

BANK_ALIASES = {
    "sbi": ["state bank of india", "sbi"],
    "hdfc": ["hdfc bank", "hdfc"],
    "icici": ["icici bank", "icici"],
    "axis": ["axis bank", "axis"],
    "kotak": ["kotak mahindra bank", "kotak"],
    "demo": ["demo bank"],   # synthetic test corpus only
}
_ARTEFACT_RE = re.compile(r"<\|im_|<\|endoftext|```|\bas an ai\b|^\s*(?:sure|certainly)\b|\[S\d+\]|"
                          r"\"(?:instruction|response)\"\s*:", re.I | re.M)
_REFERS_TO_EXCERPT_RE = re.compile(r"\b(?:the|this|given|provided|above)\s+(?:excerpt|passage|text|document "
                                   r"excerpt|extract)\b|\bthis\s+(?:part|section|portion|page)\b", re.I)
_SELF_CITE_RE = re.compile(r"(?mi)^\s*source\s*:|\b(?:PDF\s+)?pp?\.\s*\d+|\bpage\s+\d+", re.I)
_DECLINE_RE = re.compile(r"\b(?:does not|doesn't|do not) (?:contain|provide|state|mention|specify|report)|"
                         r"\bnot (?:available|provided|mentioned|specified) in\b|\bcannot (?:be )?determine", re.I)

LIMITS = {"min_response_chars": 20, "max_response_chars": 900, "max_summary_chars": 1400,
          "min_instruction_chars": 15, "max_instruction_chars": 400}


def response_body(response: str) -> str:
    """Response without the trailing canonical source line."""
    lines = response.rstrip().split("\n")
    if lines and lines[-1].lower().startswith("source:"):
        lines = lines[:-1]
    return "\n".join(lines).strip()


def build_record(plan_item: dict[str, Any], gen_row: dict[str, Any]) -> dict[str, Any]:
    """Turn (plan item, raw teacher output) into a dataset record (status decided by validate_record)."""
    parsed = gen_row.get("parsed") or {}
    source = {k: plan_item[k] for k in ["doc_id", "company", "financial_year", "fy_label", "filename",
                                        "page_start", "page_end", "pages", "chunk_id"]}
    body = (parsed.get("response") or "").strip()
    response = f"{body}\n\n{source_line(source)}" if body else ""
    return {
        "id": plan_item["id"],
        "instruction": (parsed.get("instruction") or "").strip(),
        "context": plan_item["text"],
        "response": response,
        "source": source,
        "task_category": plan_item["task_category"],
        "term": plan_item.get("term"),
        "verification_status": "failed-check",   # until validate_record says otherwise
        "generation": {"teacher": gen_row.get("teacher"), "prompt_version": gen_row.get("prompt_version"),
                       "parse_error": gen_row.get("parse_error"), "truncated": gen_row.get("truncated"),
                       "raw_output": gen_row.get("raw_output")},
        "synthetic": False,
    }


def _mentions_bank(text: str, doc_id: str) -> bool:
    t = text.lower()
    return any(a in t for a in BANK_ALIASES.get(doc_id.split("_")[0], []))


def _mentions_fy(text: str, src: dict[str, Any]) -> bool:
    allowed = fy_keys(src.get("fy_label"), src.get("financial_year"))
    ms = extract_mentions(text, strip_bullets=False, drop_source_line=False)
    keys = {m.key for m in ms if m.kind in ("fy", "year")}
    return bool(keys & allowed) or bool(re.search(r"\bfiscal\s+(?:year\s+)?20\d{2}\b", text, re.I) and keys)


def check_format(rec: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    cat = rec.get("task_category")
    if cat not in TASK_CATEGORIES:
        errs.append(f"unknown_category:{cat}")
    ins = rec.get("instruction") or ""
    resp = rec.get("response") or ""
    body = response_body(resp)
    if not (LIMITS["min_instruction_chars"] <= len(ins) <= LIMITS["max_instruction_chars"]):
        errs.append("instruction_length")
    if _REFERS_TO_EXCERPT_RE.search(ins):
        errs.append("instruction_refers_to_excerpt")
    if _ARTEFACT_RE.search(ins) or _ARTEFACT_RE.search(body):
        errs.append("chat_or_json_artefact")
    max_chars = LIMITS["max_summary_chars"] if cat == "summary" else LIMITS["max_response_chars"]
    if not (LIMITS["min_response_chars"] <= len(body) <= max_chars):
        errs.append("response_length")
    if cat == "abstention":
        if not body.startswith(ABSTENTION_PREFIX):
            errs.append("abstention_template")
        if resp.strip() != body:
            errs.append("abstention_has_source_line")
        return errs
    # answerable categories
    if _SELF_CITE_RE.search(body):
        errs.append("self_added_citation")
    if body.startswith(ABSTENTION_PREFIX) or _DECLINE_RE.search(body[:200]):
        errs.append("teacher_declined")
    src = rec.get("source") or {}
    if src and resp.rstrip().split("\n")[-1] != source_line(src):
        errs.append("source_line_missing_or_wrong")
    if src and not _mentions_bank(ins, src.get("doc_id", "")):
        errs.append("instruction_missing_bank")
    if src and not _mentions_fy(ins, src):
        errs.append("instruction_missing_fy")
    if cat == "summary":
        bullets = [ln for ln in body.split("\n") if ln.strip().startswith("- ")]
        other = [ln for ln in body.split("\n") if ln.strip() and not ln.strip().startswith("- ")]
        if not (2 <= len(bullets) <= 4) or other:
            errs.append("summary_bullets")
    if cat == "terminology" and rec.get("term"):
        head = re.sub(r"\(.*?\)", "", rec["term"]).strip().split()[0].lower()
        if head not in (ins + " " + body).lower():
            errs.append("term_not_mentioned")
    return errs


def check_numbers(rec: dict[str, Any]) -> tuple[list[str], dict[str, Any]]:
    src = rec["source"]
    body = response_body(rec["response"])
    g_resp = check_grounding(body, rec["context"], fy_label=src["fy_label"], financial_year=src["financial_year"],
                             extra_allowed=rec["instruction"])
    g_ins = check_grounding(rec["instruction"], rec["context"], fy_label=src["fy_label"],
                            financial_year=src["financial_year"])
    errs = []
    if not g_resp.ok:
        errs.append("response_number_not_grounded")
    if not g_ins.ok:
        errs.append("instruction_number_not_grounded")
    return errs, {"response": g_resp.to_dict(), "instruction": g_ins.to_dict()}


def check_source(rec: dict[str, Any], chunk_texts: dict[str, str] | None = None) -> list[str]:
    errs = []
    src = rec.get("source") or {}
    try:
        ps, pe = int(src["page_start"]), int(src["page_end"])
        if ps > pe or ps < 1:
            errs.append("bad_page_range")
        if src.get("pages") and (min(src["pages"]) != ps or max(src["pages"]) != pe):
            errs.append("pages_inconsistent")
    except (KeyError, TypeError, ValueError):
        errs.append("bad_page_range")
    if not str(src.get("chunk_id", "")).startswith(str(src.get("doc_id", "?")) + "|"):
        errs.append("chunk_doc_mismatch")
    if chunk_texts is not None:
        if src.get("chunk_id") not in chunk_texts:
            errs.append("unknown_chunk")
        elif chunk_texts[src["chunk_id"]] != rec.get("context"):
            errs.append("context_differs_from_chunk")
    return errs


def validate_record(rec: dict[str, Any], *, leak: LeakageIndex | None = None,
                    chunk_texts: dict[str, str] | None = None) -> dict[str, Any]:
    """Run all per-record checks; sets rec['verification_status'] and rec['checks']; returns rec."""
    failures: list[str] = []
    gen = rec.get("generation") or {}
    if gen.get("parse_error"):
        failures.append(f"parse:{gen['parse_error']}")
    if gen.get("truncated"):
        failures.append("parse:truncated")
    miss = missing_fields(rec)
    if miss:
        failures.append("missing_fields:" + ",".join(miss))
    details: dict[str, Any] = {}
    if not miss:
        failures += check_format(rec)
        failures += check_source(rec, chunk_texts)
        if rec["task_category"] != "abstention":
            nerr, details["numbers"] = check_numbers(rec)
            failures += nerr
            failures += [f"quality:{q}" for q in quality_failures(rec, response_body(rec["response"]))]
        if leak is not None:
            lr = leak.reasons(rec["source"]["doc_id"], rec["source"].get("pages") or
                              range(int(rec["source"]["page_start"]), int(rec["source"]["page_end"]) + 1),
                              rec["context"] + "\n" + response_body(rec["response"]) + "\n" + rec["instruction"])
            failures += [f"leakage:{r}" for r in lr]
    rec["verification_status"] = "auto-checked" if not failures else "failed-check"
    rec["checks"] = {"failures": failures, **details}
    assert rec["verification_status"] in VERIFICATION_STATUSES
    return rec


# --------------------------------------------------------------------------------------------------------------
# dataset-level checks
# --------------------------------------------------------------------------------------------------------------

def norm_instruction(s: str) -> str:
    return re.sub(r"[^a-z0-9₹% ]", "", norm_ws(s))


def find_duplicates(records: list[dict[str, Any]], near_threshold: float = 0.85) -> dict[str, str]:
    """{id_of_duplicate: id_of_kept_record} for exact and near-duplicate instructions (word 3-gram Jaccard,
    compared within the same document, where near-duplicates arise)."""
    dup: dict[str, str] = {}
    seen: dict[str, str] = {}
    by_doc: dict[str, list[tuple[str, set]]] = defaultdict(list)
    for r in records:
        key = norm_instruction(r["instruction"])
        if key in seen:
            dup[r["id"]] = seen[key]
            continue
        seen[key] = r["id"]
        sh = shingles(r["instruction"], 3)
        doc = r["source"]["doc_id"]
        hit = next((rid for rid, s in by_doc[doc] if jaccard(sh, s) >= near_threshold), None)
        if hit:
            dup[r["id"]] = hit
            continue
        by_doc[doc].append((r["id"], sh))
    return dup


def split_overlap_report(splits: dict[str, list[dict[str, Any]]], near_threshold: float = 0.6) -> dict[str, Any]:
    """Overlap between splits: shared documents, chunks, exact instructions, and near-duplicate
    (instruction + context) pairs. A clean document-level split has all counts == 0."""
    names = list(splits)
    rep: dict[str, Any] = {"shared_docs": {}, "shared_chunks": {}, "shared_instructions": {}, "near_duplicates": {}}
    sh = {n: [(r["id"], shingles(r["instruction"] + " " + (r.get("context") or ""), 5)) for r in splits[n]]
          for n in names}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            pair = f"{a}|{b}"
            da = {r["source"]["doc_id"] for r in splits[a]}
            db = {r["source"]["doc_id"] for r in splits[b]}
            ca = {r["source"]["chunk_id"] for r in splits[a]}
            cb = {r["source"]["chunk_id"] for r in splits[b]}
            ia = {norm_instruction(r["instruction"]) for r in splits[a]}
            ib = {norm_instruction(r["instruction"]) for r in splits[b]}
            rep["shared_docs"][pair] = sorted(da & db)
            rep["shared_chunks"][pair] = sorted(ca & cb)
            rep["shared_instructions"][pair] = len(ia & ib)
            nd = []
            for ida, sa in sh[a]:
                for idb, sb in sh[b]:
                    if jaccard(sa, sb) >= near_threshold:
                        nd.append((ida, idb))
            rep["near_duplicates"][pair] = nd
    rep["clean"] = (not any(rep["shared_docs"].values()) and not any(rep["shared_chunks"].values())
                    and not any(rep["shared_instructions"].values()) and not any(rep["near_duplicates"].values()))
    return rep


def failure_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    c: Counter = Counter()
    by_cat: dict[str, Counter] = defaultdict(Counter)
    for r in records:
        fs = {f.split(":")[0] if f.startswith(("parse", "missing_fields", "duplicate_of")) else f
              for f in r["checks"]["failures"]}
        for f in fs:
            c[f] += 1
            by_cat[r["task_category"]][f] += 1
        by_cat[r["task_category"]]["_total"] += 1
        if not fs:
            by_cat[r["task_category"]]["_passed"] += 1
    return {"failure_reasons": dict(c.most_common()), "by_category": {k: dict(v) for k, v in by_cat.items()}}


__all__ = ["build_record", "validate_record", "find_duplicates", "split_overlap_report", "failure_summary",
           "response_body", "page_ref"]
