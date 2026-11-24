"""Leakage protection between the held-out benchmark and the training data.

The held-out evaluation reuses the RAG project's 20-question benchmark. A source chunk is EXCLUDED from dataset
generation if any of the following holds (all checked before generation, and again on the final dataset):

1. ``gold_page``      – it covers a page cited as gold evidence by any benchmark question;
2. ``near_duplicate`` – its word 5-gram shingles overlap a gold page by >= threshold (containment in either
                        direction), which catches the same paragraph repeated on another page or in the next
                        year's report;
3. ``gold_quote``     – it contains a gold evidence quote verbatim (whitespace/case-normalised);
4. ``answer_figure``  – it belongs to the same bank as a benchmark question and contains one of that question's
                        answer figures (required/optional numbers and figures in the expected answer, ignoring
                        very short numbers such as "8") or required answer strings (dates).

Rule 4 is deliberately conservative: a figure such as SBI's FY2026 net profit is repeated on many pages of the
report, and a training example built on any of them would teach the benchmark answer.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable

from .numbers import digits_key, extract_mentions, normalise_text

_WORD_RE = re.compile(r"[a-z0-9₹%]+(?:[.,][0-9]+)*")


def bank_of(doc_id: str) -> str:
    return doc_id.split("_")[0]


def norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", normalise_text(text).lower()).strip()


def shingles(text: str, n: int = 5) -> set[tuple[str, ...]]:
    words = _WORD_RE.findall(normalise_text(text).lower())
    if len(words) < n:
        return {tuple(words)} if words else set()
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def containment(a: set, b: set) -> float:
    """max(|a∩b|/|a|, |a∩b|/|b|): high if either text is (mostly) contained in the other."""
    if not a or not b:
        return 0.0
    inter = len(a & b)
    return max(inter / len(a), inter / len(b))


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _n_digits(key: str) -> int:
    return sum(ch.isdigit() for ch in key)


@dataclass
class LeakageIndex:
    gold_pages: set[tuple[str, int]]
    gold_page_shingles: dict[tuple[str, int], set]
    gold_quotes: list[tuple[str, str]]                 # (bank, normalised quote)
    answer_keys: dict[str, set[str]]                   # bank -> digit keys
    answer_strings: dict[str, set[str]]                # bank -> lower-case strings
    near_dup_threshold: float = 0.5
    shingle_n: int = 5
    min_answer_digits: int = 3
    qids_by_key: dict[tuple[str, str], set[str]] = field(default_factory=dict)

    @classmethod
    def build(cls, questions: list[dict[str, Any]], gold_page_texts: dict[tuple[str, int], str], *,
              near_dup_threshold: float = 0.5, shingle_n: int = 5, min_answer_digits: int = 3) -> "LeakageIndex":
        gold_pages: set[tuple[str, int]] = set()
        quotes: list[tuple[str, str]] = []
        keys: dict[str, set[str]] = {}
        strings: dict[str, set[str]] = {}
        qids: dict[tuple[str, str], set[str]] = {}
        for q in questions:
            banks = {bank_of(ev["doc_id"]) for ev in q.get("gold_evidence", [])}
            for ev in q.get("gold_evidence", []):
                gold_pages.add((ev["doc_id"], int(ev["page"])))
                if ev.get("evidence_quote"):
                    quotes.append((bank_of(ev["doc_id"]), norm_ws(ev["evidence_quote"])))
            nums: list[str] = []
            for grp in q.get("required_numbers", []) + q.get("optional_numbers", []):
                nums += list(grp)
            nums += [m.raw for m in extract_mentions(q.get("expected_answer", "")) if m.kind == "value"]
            for b in banks:
                for n in nums:
                    k = digits_key(n)
                    if _n_digits(k) >= min_answer_digits:
                        keys.setdefault(b, set()).add(k)
                        qids.setdefault((b, k), set()).add(q["id"])
                for grp in q.get("required_strings", []) or []:
                    for s in grp:
                        strings.setdefault(b, set()).add(s.lower())
        sh = {k: shingles(t, shingle_n) for k, t in gold_page_texts.items()}
        missing = gold_pages - set(gold_page_texts)
        if missing:
            raise ValueError(f"gold page text missing for {sorted(missing)[:5]} ... ({len(missing)} pages)")
        return cls(gold_pages, sh, quotes, keys, strings, near_dup_threshold, shingle_n, min_answer_digits, qids)

    # -------------------------------------------------------------------------------------------------------
    def reasons(self, doc_id: str, pages: Iterable[int], text: str) -> list[str]:
        """Why a piece of text from (doc_id, pages) must be excluded; [] means it is eligible."""
        out: list[str] = []
        pages = [int(p) for p in pages]
        if any((doc_id, p) in self.gold_pages for p in pages):
            out.append("gold_page")
        sh = shingles(text, self.shingle_n)
        best = max((containment(sh, g) for g in self.gold_page_shingles.values()), default=0.0)
        if best >= self.near_dup_threshold:
            out.append("near_duplicate")
        bank = bank_of(doc_id)
        nt = norm_ws(text)
        if any(b == bank and q and q in nt for b, q in self.gold_quotes):
            out.append("gold_quote")
        keys = self.answer_keys.get(bank, set())
        if keys:
            text_keys = {m.key for m in extract_mentions(text, strip_bullets=False, drop_source_line=False)
                         if m.kind == "value"}
            if text_keys & keys:
                out.append("answer_figure")
        if any(s in nt for s in self.answer_strings.get(bank, set())):
            out.append("answer_string")
        return out

    def max_gold_similarity(self, text: str) -> float:
        sh = shingles(text, self.shingle_n)
        return max((containment(sh, g) for g in self.gold_page_shingles.values()), default=0.0)
