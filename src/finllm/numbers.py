"""Unit-aware extraction and grounding of numbers in financial text.

The central rule of this project's dataset is: *every number in a response must occur in its source excerpt with
the same unit*. "₹ 1,234 crore" and "₹ 1,234 billion" are different claims (ICICI Bank reports in ₹ billion, most
other banks in ₹ crore), and "₹ 27.15 lakh crore" is not the same string as "₹ 27,14,715 crore" even though the
values are close: a rounded or converted figure is a *computed* claim and is rejected.

Matching rules (see :func:`check_grounding`):

* Numbers are compared on their digits, ignoring grouping commas, so the Indian grouping "27,14,715" equals the
  Western grouping "2,714,715"; trailing decimal zeros are ignored ("8.00" == "8").
* A number with a scale unit (crore, lakh, billion, million, thousand, trillion) or a percentage / bps / "times"
  unit must appear in the source either
    - directly followed by the same unit ("exact"), or
    - without an attached unit in a source that declares that unit for its tables, e.g. "(₹ in crore)",
      "₹ crore", "(000s omitted)", "(%)" ("table_unit").
  If the number occurs only with a *different* unit the result is "unit_mismatch".
* A number with only a currency sign ("₹ 8 per share") needs a source occurrence with a currency sign, or an
  unattached occurrence in a source that uses the rupee sign ("currency_context").
* A number without any unit must occur somewhere in the source (dates, counts, Basel "Tier 1" ...).
* Financial-year labels ("FY2024-25", "2023-24") and years are checked against the source text *and* the
  document's own FY metadata, because responses legitimately name the report's year.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

# --- normalisation -------------------------------------------------------------------------------------------

_SPACE_RE = re.compile(r"[    ]")
_DASH_RE = re.compile(r"[‐‑‒–—−]")
_RUPEE_RE = re.compile(r"(?:\bRs\.?|\bINR\b|`(?=\s?\d))", re.I)


def normalise_text(text: str) -> str:
    """Unify spaces, dashes and rupee notations so that regexes see one spelling."""
    text = _SPACE_RE.sub(" ", text or "")
    text = _DASH_RE.sub("-", text)
    text = _RUPEE_RE.sub("₹", text)
    return text


def digits_key(num: str) -> str:
    """Canonical form of a numeric string: no grouping commas, no sign, no trailing decimal zeros."""
    s = num.replace(",", "").replace(" ", "").lstrip("+-(").rstrip(")")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    s = s.lstrip("0") or "0" if not s.startswith("0.") else s
    return s


# --- units -----------------------------------------------------------------------------------------------------

SCALE_UNITS = {"crore", "lakh", "billion", "million", "thousand", "trillion"}
RATIO_UNITS = {"percent", "bps", "times"}

_UNIT_PATTERNS: list[tuple[str, str]] = [
    ("lakh crore", r"lakh\s+crores?"),           # e.g. "₹ 27.15 lakh crore": its own unit, never equal to crore
    ("crore", r"crores?\b|cr\b\.?"),
    ("lakh", r"lakhs?\b|lacs?\b"),
    ("billion", r"billions?\b|bn\b"),
    ("million", r"millions?\b|mn\b"),
    ("trillion", r"trillions?\b|tn\b"),
    ("thousand", r"thousands?\b|'000s?\b|’000s?\b"),
    ("percent", r"%|per\s?cent\b|percent\b|pc\b"),
    ("bps", r"bps\b|basis\s+points?\b|bp\b"),
    ("times", r"times\b|x\b"),
]
_UNIT_RE = re.compile(r"\s*(?:" + "|".join(f"(?P<u{i}>{p})" for i, (_, p) in enumerate(_UNIT_PATTERNS)) + r")",
                      re.I)

# A number: digits with optional grouping commas and decimals. Not part of a word or a longer number.
_NUM_RE = re.compile(r"(?<![\w.])(?P<num>\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?!\d)(?![.,]\d)")
_FY_RE = re.compile(r"\b(?:FY\s?'?)?((?:19|20)\d{2})\s?-\s?((?:19|20)?\d{2})\b", re.I)
_FY_SHORT_RE = re.compile(r"\bFY\s?'?(\d{2,4})\b", re.I)

# Table-level unit declarations, e.g. "(₹ in crore)", "₹ crore", "(000s omitted)", "(in %)", "(%)".
_DECL_PATTERNS = {
    "crore": r"(?:₹|rupees?)\s*(?:in\s+)?crores?\b|\bin\s+crores?\b|\(\s*crores?\s*\)",
    "lakh": r"(?:₹|rupees?)\s*(?:in\s+)?lakhs?\b|\bin\s+lakhs?\b",
    "billion": r"(?:₹|rupees?)\s*(?:in\s+)?billions?\b|\bin\s+billions?\b|\(\s*billions?\s*\)",
    "million": r"(?:₹|rupees?|us\$|usd)\s*(?:in\s+)?millions?\b|\bin\s+millions?\b|\(\s*millions?\s*\)",
    "thousand": r"(?:₹|rupees?)\s*(?:in\s+)?(?:thousands?|'000s?|’000s?)|000s?\s+omitted|\bin\s+thousands?\b",
    "trillion": r"(?:₹|rupees?)\s*(?:in\s+)?trillions?\b|\bin\s+trillions?\b",
    "percent": r"\(\s*%\s*\)|\bin\s+%|\(\s*in\s+%\s*\)|\(\s*per\s?cent\s*\)|\bin\s+per\s?cent\b",
}
_DECL_RE = {u: re.compile(p, re.I) for u, p in _DECL_PATTERNS.items()}

_BULLET_RE = re.compile(r"(?m)^\s*(?:[-*•]|\d{1,2}[.)])\s+")
_SOURCE_LINE_RE = re.compile(r"(?mi)^\s*source\s*:.*$")


@dataclass(frozen=True)
class NumberMention:
    raw: str                 # the number as written
    key: str                 # digits_key(raw)
    unit: str | None         # normalised unit or None
    currency: bool           # preceded by a rupee sign
    start: int
    kind: str = "value"      # value | year | fy

    def label(self) -> str:
        cur = "₹" if self.currency else ""
        return f"{cur}{self.raw}{(' ' + self.unit) if self.unit else ''}"


def _unit_at(text: str, pos: int) -> tuple[str | None, int]:
    m = _UNIT_RE.match(text, pos)
    if not m:
        return None, pos
    for i, (name, _) in enumerate(_UNIT_PATTERNS):
        if m.group(f"u{i}"):
            return name, m.end()
    return None, pos  # pragma: no cover


def _has_currency_before(text: str, start: int) -> bool:
    window = text[max(0, start - 4):start]
    return "₹" in window


def extract_mentions(text: str, strip_bullets: bool = True, drop_source_line: bool = True) -> list[NumberMention]:
    """All number mentions in `text`, with unit and currency, including year / FY labels (``kind``)."""
    t = normalise_text(text)
    if drop_source_line:
        t = _SOURCE_LINE_RE.sub(" ", t)
    if strip_bullets:
        t = _BULLET_RE.sub(lambda m: " " * len(m.group(0)), t)
    out: list[NumberMention] = []
    fy_spans: list[tuple[int, int]] = []
    for m in _FY_RE.finditer(t):
        fy_spans.append(m.span())
        out.append(NumberMention(m.group(0), f"fy:{m.group(1)}-{m.group(2)[-2:]}", None, False, m.start(), "fy"))
    for m in _FY_SHORT_RE.finditer(t):
        if any(a <= m.start() < b for a, b in fy_spans):
            continue
        fy_spans.append(m.span())
        y = m.group(1)
        y4 = y if len(y) == 4 else "20" + y
        out.append(NumberMention(m.group(0), f"year:{y4}", None, False, m.start(), "fy"))
    for m in _NUM_RE.finditer(t):
        if any(a <= m.start() < b for a, b in fy_spans):
            continue
        raw = m.group("num")
        unit, _ = _unit_at(t, m.end())
        cur = _has_currency_before(t, m.start())
        key = digits_key(raw)
        is_year = unit is None and not cur and re.fullmatch(r"(19|20)\d{2}", raw) is not None
        out.append(NumberMention(raw, f"year:{raw}" if is_year else key, unit, cur, m.start(),
                                 "year" if is_year else "value"))
    out.sort(key=lambda x: x.start)
    return out


def declared_units(text: str) -> set[str]:
    """Units the source declares at table/page level (used for numbers printed without a unit)."""
    t = normalise_text(text)
    return {u for u, rx in _DECL_RE.items() if rx.search(t)}


def fy_keys(fy_label: str | None = None, financial_year: str | None = None) -> set[str]:
    """Year keys implied by the document metadata, e.g. fy_label "2022-23" + financial_year "FY2023"."""
    keys: set[str] = set()
    for s in (fy_label, financial_year):
        if not s:
            continue
        for m in extract_mentions(s, strip_bullets=False, drop_source_line=False):
            keys.add(m.key)
            if m.key.startswith("fy:"):
                a, b = m.key[3:].split("-")
                keys.update({f"year:{a}", f"year:{a[:2]}{b}"})
            if m.key.startswith("year:"):
                y = int(m.key[5:])
                keys.update({f"fy:{y - 1}-{str(y)[-2:]}", f"year:{y - 1}"})
    return keys


def _source_year_keys(mentions: list[NumberMention]) -> set[str]:
    keys = set()
    for m in mentions:
        if m.kind in ("fy", "year"):
            keys.add(m.key)
            if m.key.startswith("fy:"):
                a, b = m.key[3:].split("-")
                keys.update({f"year:{a}", f"year:{a[:2]}{b}"})
        elif m.kind == "value" and re.fullmatch(r"(19|20)\d{2}", m.key):
            keys.add(f"year:{m.key}")
    return keys


# --- grounding check -------------------------------------------------------------------------------------------

@dataclass
class NumberVerdict:
    number: str
    unit: str | None
    status: str  # exact | table_unit | currency_context | plain | year_ok | unit_mismatch | not_in_source
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.status in {"exact", "table_unit", "currency_context", "plain", "year_ok"}


@dataclass
class GroundingReport:
    verdicts: list[NumberVerdict] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(v.ok for v in self.verdicts)

    @property
    def failures(self) -> list[NumberVerdict]:
        return [v for v in self.verdicts if not v.ok]

    def to_dict(self) -> dict:
        return {"ok": self.ok, "n_numbers": len(self.verdicts),
                "failures": [asdict(v) for v in self.failures],
                "checked": [asdict(v) for v in self.verdicts]}


def check_grounding(response: str, source: str, *, fy_label: str | None = None,
                    financial_year: str | None = None, extra_allowed: str = "") -> GroundingReport:
    """Check every number of `response` against `source` (see module docstring for the rules).

    `extra_allowed` is text whose plain (unit-less) numbers are also acceptable, e.g. the question itself.
    """
    src_mentions = extract_mentions(source, strip_bullets=False, drop_source_line=False)
    by_key: dict[str, list[NumberMention]] = {}
    for m in src_mentions:
        if m.kind == "value":
            by_key.setdefault(m.key, []).append(m)
    decl = declared_units(source)
    src_has_rupee = "₹" in normalise_text(source)
    year_ok = _source_year_keys(src_mentions) | fy_keys(fy_label, financial_year)
    extra_keys = {m.key for m in extract_mentions(extra_allowed)} if extra_allowed else set()

    report = GroundingReport()
    seen: set[tuple[str, str | None, bool]] = set()
    for m in extract_mentions(response):
        sig = (m.key, m.unit, m.currency)
        if sig in seen:
            continue
        seen.add(sig)
        if m.kind in ("fy", "year"):
            ok = m.key in year_ok
            report.verdicts.append(NumberVerdict(m.raw, None, "year_ok" if ok else "not_in_source",
                                                 "" if ok else "year/FY not in source or document metadata"))
            continue
        occ = by_key.get(m.key, [])
        if not occ:
            # a bare number repeated from the question is fine; a number with a unit must be in the source
            if m.unit is None and not m.currency and m.key in extra_keys:
                report.verdicts.append(NumberVerdict(m.raw, None, "plain", "number taken from the question"))
            else:
                report.verdicts.append(NumberVerdict(m.raw, m.unit, "not_in_source"))
            continue
        if m.unit is None and not m.currency:
            report.verdicts.append(NumberVerdict(m.raw, None, "plain"))
            continue
        if m.unit is None and m.currency:
            if any(o.currency for o in occ):
                report.verdicts.append(NumberVerdict(m.raw, "rupee", "exact"))
            elif src_has_rupee and any(o.unit is None for o in occ):
                report.verdicts.append(NumberVerdict(m.raw, "rupee", "currency_context"))
            else:
                report.verdicts.append(NumberVerdict(m.raw, "rupee", "unit_mismatch",
                                                     "source never shows this number as a rupee amount"))
            continue
        if any(o.unit == m.unit for o in occ):
            report.verdicts.append(NumberVerdict(m.raw, m.unit, "exact"))
        elif m.unit in decl and any(o.unit is None for o in occ):
            report.verdicts.append(NumberVerdict(m.raw, m.unit, "table_unit",
                                                 f"source declares '{m.unit}' at table/page level"))
        else:
            seen_units = sorted({o.unit or "none" for o in occ})
            report.verdicts.append(NumberVerdict(m.raw, m.unit, "unit_mismatch",
                                                 f"source shows this number with unit(s): {', '.join(seen_units)}"))
    return report


def value_keys(text: str) -> set[str]:
    """Digit keys of all non-year numbers in `text` (helper for leakage and evaluation checks)."""
    return {m.key for m in extract_mentions(text, strip_bullets=False, drop_source_line=False) if m.kind == "value"}
