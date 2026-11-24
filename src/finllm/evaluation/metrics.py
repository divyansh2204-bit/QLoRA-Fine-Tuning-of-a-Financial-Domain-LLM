"""Deterministic evaluation metrics (no LLM judge).

Benchmark questions (RAG project's 20-question set; gold answers NEEDS HUMAN VERIFICATION):
  number_match       every required-number group has an alternative in the answer (digits compared, so
                     "27,14,715" == "2714715")
  string_match       every required-string group (e.g. a date) has an alternative in the answer
  unit_match         one of the required units appears in the answer
  factual_correct    answerable, not abstained, number_match and string_match (same rule as the RAG project)
  abstained          answer declines (see ABSTAIN_RE); correct_abstention for the 3 unanswerable questions,
                     over_abstention for answerable ones
  unsupported_numbers numbers in the answer found in NONE of: provided excerpts, the question's gold evidence
                     pages, the question and the reference answer (years / FY labels excluded) — potential
                     hallucinations
  format_ok          not truncated, no chat/JSON artefacts, <= 1,200 characters, and any rupee/percent figure
                     carries a unit
Internal test split (generated examples from held-out reports, answered with their excerpt):
  numbers_grounded   every number in the answer is in the excerpt with the same unit (numbers.check_grounding)
  ref_number_recall  fraction of the reference answer's numbers that the answer reproduces
  rouge_l_f1         LCS-based ROUGE-L F1 against the reference (word level, implemented here)
  source_line_ok     ends with the exact canonical "Source: ..." line (the trained output format)
  abstention_ok      abstains on abstention items, answers on the others
"""
from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Any

from ..numbers import check_grounding, digits_key, extract_mentions, normalise_text
from ..schema import source_line

ABSTAIN_RE = re.compile(
    r"INSUFFICIENT_EVIDENCE|\b(?:does|do|did) not (?:contain|provide|include|state|mention|specify|report|have)\b|"
    r"\bnot (?:available|provided|mentioned|stated|specified|reported|disclosed)\b|\bcannot (?:answer|determine|"
    r"provide|find|be determined)\b|\bcan(?:no|')t (?:answer|determine|provide)\b|\bunable to\b|"
    r"\bI (?:do not|don't) (?:have|know)\b|\bno (?:information|data) (?:is |was )?(?:available|provided)\b|"
    r"\bnot (?:able|possible) to (?:answer|determine|provide)\b", re.I)
_ARTEFACT_RE = re.compile(r"<\|im_|<\|endoftext|```|\"(?:instruction|response)\"\s*:", re.I)
_CITE_RE = re.compile(r"[\[(]\s*S\d+[^\[\]()]*[\])]")


def is_abstention(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return True
    # an answer that leads with a refusal; a passing "not stated" late in a long answer is not an abstention
    return bool(ABSTAIN_RE.search(t[:220]))


def strip_citations(text: str) -> str:
    return _CITE_RE.sub(" ", text or "")


def _value_keys(text: str) -> set[str]:
    return {m.key for m in extract_mentions(strip_citations(text), strip_bullets=True) if m.kind == "value"}


def score_benchmark_answer(q: dict[str, Any], answer: str, *, contexts: list[str] | None = None,
                           gold_texts: list[str] | None = None, truncated: bool = False) -> dict[str, Any]:
    ans = strip_citations(answer or "")
    ans_l = normalise_text(ans).lower()
    keys = _value_keys(ans)
    abstained = is_abstention(ans)
    req_nums = q.get("required_numbers") or []
    req_str = q.get("required_strings") or []
    num_groups = [any(digits_key(a) in keys for a in g) for g in req_nums]
    str_groups = [any(a.lower() in ans_l for a in g) for g in req_str]
    units = q.get("required_units") or []
    support = " ".join((contexts or []) + (gold_texts or []) + [q.get("question", ""), q.get("expected_answer", "")])
    support_keys = _value_keys(support)
    unsupported = sorted(k for k in keys if k not in support_keys)
    ments = [m for m in extract_mentions(ans) if m.kind == "value"]
    unitless_money = [m.raw for m in ments if m.currency and m.unit is None and len(m.key.replace(".", "")) >= 4]
    fmt_errors = []
    if truncated:
        fmt_errors.append("truncated")
    if _ARTEFACT_RE.search(answer or ""):
        fmt_errors.append("artefact")
    if len(answer or "") > 1200:
        fmt_errors.append("too_long")
    if unitless_money:
        fmt_errors.append("amount_without_scale_unit")
    answerable = bool(q.get("answerable", True))
    number_match = all(num_groups) if req_nums else None
    string_match = all(str_groups) if req_str else None
    out = {
        "qid": q["id"], "question_type": q.get("question_type"), "answerable": answerable, "abstained": abstained,
        "number_match": number_match, "number_groups_matched": f"{sum(num_groups)}/{len(num_groups)}" if req_nums else "",
        "string_match": string_match,
        "unit_match": (any(u.lower() in ans_l for u in units) if units else None),
        "n_numbers": len(keys), "n_unsupported_numbers": len(unsupported), "unsupported_numbers": " ".join(unsupported),
        "format_ok": not fmt_errors, "format_errors": ",".join(fmt_errors), "answer_chars": len(answer or ""),
    }
    if contexts:
        g = check_grounding(ans, "\n".join(contexts))
        out["numbers_grounded_in_context"] = g.ok
    if answerable:
        out["factual_correct"] = bool(not abstained and number_match is not False and string_match is not False
                                      and (req_nums or req_str))
        out["correct_abstention"] = None
        out["over_abstention"] = abstained
    else:
        out["factual_correct"] = None
        out["correct_abstention"] = abstained
        out["over_abstention"] = None
    return out


def _lcs(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def rouge_l_f1(pred: str, ref: str) -> float:
    tok = lambda s: re.findall(r"\w+(?:[.,]\d+)*|%|₹", normalise_text(s).lower())
    p, r = tok(pred), tok(ref)
    lcs = _lcs(p, r)
    if lcs == 0:
        return 0.0
    prec, rec = lcs / len(p), lcs / len(r)
    return 2 * prec * rec / (prec + rec)


def score_internal_answer(rec: dict[str, Any], answer: str, truncated: bool = False) -> dict[str, Any]:
    src = rec["source"]
    ref = rec["response"]
    ref_body = ref.rsplit("\n", 1)[0] if ref.rstrip().split("\n")[-1].startswith("Source:") else ref
    ans_body = answer.rsplit("\n", 1)[0] if (answer or "").rstrip().split("\n")[-1].lower().startswith("source:") \
        else (answer or "")
    is_abs_item = rec["task_category"] == "abstention"
    abstained = is_abstention(answer)
    g = check_grounding(ans_body, rec["context"], fy_label=src["fy_label"], financial_year=src["financial_year"],
                        extra_allowed=rec["instruction"])
    ref_keys = _value_keys(ref_body)
    got = _value_keys(ans_body)
    return {
        "id": rec["id"], "task_category": rec["task_category"], "abstained": abstained,
        "abstention_ok": abstained if is_abs_item else (not abstained),
        "numbers_grounded": g.ok, "n_ungrounded": len(g.failures),
        "ref_number_recall": (len(ref_keys & got) / len(ref_keys)) if ref_keys else None,
        "rouge_l_f1": round(rouge_l_f1(ans_body, ref_body), 4),
        "source_line_ok": (None if is_abs_item else (answer or "").rstrip().split("\n")[-1] == source_line(src)),
        "truncated": truncated, "answer_chars": len(answer or ""),
    }


def _mean(xs):
    """Mean of applicable values: None and NaN (pandas' encoding of "not applicable") are skipped."""
    xs = [float(x) for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return round(sum(xs) / len(xs), 4) if xs else None


def summarise_benchmark(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ans = [r for r in rows if r["answerable"]]
    un = [r for r in rows if not r["answerable"]]
    lat = [r.get("latency_s") for r in rows if r.get("latency_s") is not None]
    return {
        "n": len(rows),
        "factual_correct": f"{sum(bool(r['factual_correct']) for r in ans)}/{len(ans)}",
        "number_match": f"{sum(bool(r['number_match']) for r in ans if r['number_match'] is not None)}/"
                        f"{sum(r['number_match'] is not None for r in ans)}",
        "over_abstention": f"{sum(bool(r['over_abstention']) for r in ans)}/{len(ans)}",
        "correct_abstention": f"{sum(bool(r['correct_abstention']) for r in un)}/{len(un)}",
        "answers_with_unsupported_numbers": f"{sum(r['n_unsupported_numbers'] > 0 for r in rows)}/{len(rows)}",
        "format_ok": f"{sum(bool(r['format_ok']) for r in rows)}/{len(rows)}",
        "mean_latency_s": _mean(lat),
    }


def summarise_internal(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by = defaultdict(list)
    for r in rows:
        by[r["task_category"]].append(r)
    def agg(rs):
        return {"n": len(rs), "numbers_grounded": _mean([r["numbers_grounded"] for r in rs
                                                          if r["task_category"] != "abstention"]),
                "ref_number_recall": _mean([r["ref_number_recall"] for r in rs]),
                "rouge_l_f1": _mean([r["rouge_l_f1"] for r in rs]),
                "source_line_ok": _mean([r["source_line_ok"] for r in rs]),
                "abstention_ok": _mean([r["abstention_ok"] for r in rs])}
    return {"all": agg(rows), **{k: agg(v) for k, v in sorted(by.items())}}
