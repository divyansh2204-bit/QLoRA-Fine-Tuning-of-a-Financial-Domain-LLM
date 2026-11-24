"""Reproducible document-level train / validation / test splits, and derived abstention examples."""
from __future__ import annotations

import random
from collections import Counter
from typing import Any

from .numbers import value_keys
from .schema import ABSTENTION_PREFIX

ABSTENTION_RESPONSE = (f"{ABSTENTION_PREFIX} contain the information needed to answer this question, so I cannot "
                       "answer it from this excerpt.")


def assign_split(doc_id: str, validation_docs: list[str], test_docs: list[str]) -> str:
    if set(validation_docs) & set(test_docs):
        raise ValueError("a document cannot be in both validation and test")
    if doc_id in test_docs:
        return "test"
    if doc_id in validation_docs:
        return "validation"
    return "train"


def split_records(records: list[dict[str, Any]], validation_docs: list[str], test_docs: list[str]
                  ) -> dict[str, list[dict[str, Any]]]:
    """Document-level split: every record of a report goes to the same split. Order is deterministic (by id)."""
    out: dict[str, list[dict[str, Any]]] = {"train": [], "validation": [], "test": []}
    for r in sorted(records, key=lambda r: r["id"]):
        s = assign_split(r["source"]["doc_id"], validation_docs, test_docs)
        r["split"] = s
        out[s].append(r)
    return out


def derive_abstention_examples(records: list[dict[str, Any]], chunk_pool: list[dict[str, Any]], n: int, *,
                               seed: int = 42, min_page_gap: int = 3) -> list[dict[str, Any]]:
    """Pair real questions with a DIFFERENT excerpt of the same report that does not contain the answer.

    Source question: an auto-checked fact_extraction/comparison record A.
    Context: a chunk B of the same document, >= `min_page_gap` pages away from A's pages, sharing none of the
    numbers in A's response (so B cannot state A's answer figures). The response is a fixed abstention template.
    These are derived programmatically (no teacher involved) and are labelled task_category = "abstention".
    """
    rng = random.Random(seed)
    cands = [r for r in records if r["verification_status"] == "auto-checked"
             and r["task_category"] in ("fact_extraction", "comparison")]
    rng.shuffle(cands)
    pool_by_doc: dict[str, list[dict[str, Any]]] = {}
    for c in chunk_pool:
        pool_by_doc.setdefault(c["doc_id"], []).append(c)
    used_chunks = {r["source"]["chunk_id"] for r in records}
    out = []
    for a in cands:
        if len(out) >= n:
            break
        keys = value_keys(a["response"].rsplit("\n", 1)[0])
        if not keys:
            continue
        options = [c for c in pool_by_doc.get(a["source"]["doc_id"], [])
                   if c["chunk_id"] not in used_chunks
                   and (int(c["page_start"]) - int(a["source"]["page_end"]) >= min_page_gap
                        or int(a["source"]["page_start"]) - int(c["page_end"]) >= min_page_gap)
                   and not (value_keys(c["text"]) & keys)]
        if not options:
            continue
        b = options[rng.randrange(len(options))]
        used_chunks.add(b["chunk_id"])
        src = {k: b[k] for k in ["doc_id", "company", "financial_year", "fy_label", "filename", "page_start",
                                 "page_end", "pages", "chunk_id"]}
        out.append({
            "id": f"{b['chunk_id'].replace('|', '_')}__abstention",
            "instruction": a["instruction"], "context": b["text"], "response": ABSTENTION_RESPONSE,
            "source": src, "task_category": "abstention", "term": None,
            "verification_status": "failed-check",
            "generation": {"derived_from": a["id"], "method": "question paired with a non-answering excerpt of "
                           "the same report (answer figures absent)"},
            "synthetic": False,
        })
    return out


def cap_examples(records: list[dict[str, Any]], max_n: int, seed: int = 42) -> list[dict[str, Any]]:
    """Deterministically keep at most max_n records, proportionally per category."""
    if len(records) <= max_n:
        return records
    rng = random.Random(seed)
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for r in sorted(records, key=lambda r: r["id"]):
        by_cat.setdefault(r["task_category"], []).append(r)
    total = len(records)
    keep: list[dict[str, Any]] = []
    for cat, rs in sorted(by_cat.items()):
        k = round(max_n * len(rs) / total)
        rng.shuffle(rs)
        keep += rs[:k]
    keep = sorted(keep, key=lambda r: r["id"])[:max_n]
    return keep


def split_stats(splits: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    return {s: {"n": len(rs), "docs": sorted({r["source"]["doc_id"] for r in rs}),
                "categories": dict(Counter(r["task_category"] for r in rs))} for s, rs in splits.items()}
