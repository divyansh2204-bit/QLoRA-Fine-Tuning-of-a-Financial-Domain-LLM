"""Semantic quality checks added in Phase C (number grounding alone is not enough).

Each check returns a list of failure codes ([] = pass). They are deterministic, lexicon-based heuristics: they catch
the failure patterns observed in the teacher's output, and they can have false positives (an item is then dropped,
never "fixed"). They never loosen any earlier check.

* ``metric_mismatch``             – the answer names a metric, but not the one the question asks for (asked
                                    "CASA ratio", answered "CASA deposits grew 12%"); or the question asks for a
                                    ratio-type metric and the answer contains no ratio/percentage. A bare figure that
                                    names no metric is not flagged.
* ``unsupported_comparative``     – the answer makes a comparison / trend claim ("increased", "declined",
                                    "year-on-year", "compared with the previous year") that the source does not state:
                                    no comparative wording of that kind in the source statements (sentences / table
                                    blocks) that contain the answer's figures.
* ``unsupported_direction``       – the answer says up (increase/grew/rose…) or down (decline/fell…) but the source
                                    only states the opposite direction.
* ``comparative_direction_contradicts_figures`` – "increased from 9.2% to 6.5%": the stated direction contradicts
                                    the two figures it cites.
* ``compared_figures_not_from_same_statement`` – a comparison whose figures never occur together in one source
                                    sentence / table block (e.g. two different metrics, 92% attendance vs 97%
                                    confidence, presented as one metric changing).
* ``target_as_actual``            – the answer reports a target / plan / projection ("by fiscal 2026", "target",
                                    "aim", "expected to") although the question asks for a reported value; or a figure
                                    that the source only states as a target is given without the question asking
                                    about targets.
* ``comparison_without_two_figures`` – a `comparison` item whose answer does not contain two figures (dates such as
                                    "April 1, 2023" do not count).
* ``comparison_without_comparison`` – a `comparison` item whose answer states facts but compares nothing.
* ``quantitative_question_without_figure`` – the question asks how much / how many / what percentage / what value,
                                    and the answer contains no figure ("a certain percentage", "no specific value").
* ``instruction_not_a_question``  – the instruction is not a question or request (e.g. just "State Bank of India
                                    FY2026").
"""
from __future__ import annotations

import re
from typing import Any

from .numbers import extract_mentions, normalise_text

# ---------------------------------------------------------------------------------------------------------------
# metric lexicon: id -> regex (aliases). Distinct ids where a near-synonym is a different metric (CASA ratio vs
# CASA deposits; net vs gross NPA).
# ---------------------------------------------------------------------------------------------------------------
METRICS: dict[str, str] = {
    "casa_ratio": r"casa\s+ratio|casa\s*\(\s*%\s*\)|share of casa|casa (?:deposits )?(?:as a )?(?:%|per ?cent|percentage|proportion|share) of (?:total )?deposits",
    "casa_deposits": r"casa (?:deposits|balances|book|base)|current and savings account (?:deposits|balances)",
    "net_profit": r"net profit|profit after tax|\bpat\b|net income|net earnings|profit for the (?:year|period)",
    "operating_profit": r"operating profit|\bppop\b|pre-provision",
    "nii": r"net interest income|\bnii\b",
    "nim": r"net interest margin|\bnim\b",
    "gross_npa": r"gross npa|\bgnpa|gross non[- ]performing",
    "net_npa": r"net npa|\bnnpa|net non[- ]performing",
    "pcr": r"provision(?:ing)? coverage|\bpcr\b",
    "capital_adequacy": r"capital adequacy|\bcrar\b|\bcar\b|total capital ratio|capital to risk",
    "cet1": r"\bcet\s?-?1\b|common equity tier",
    "lcr": r"liquidity coverage|\blcr\b",
    "nsfr": r"net stable funding|\bnsfr\b",
    "roa": r"return on (?:average )?assets|\broaa?\b",
    "roe": r"return on (?:average )?(?:equity|net worth)|\broae?\b|\brone?\b",
    "cost_to_income": r"cost[- ]to[- ]income|cost[- ]income",
    "eps": r"earnings per share|\beps\b",
    "dividend": r"dividend",
    "fee_income": r"fee income|fees? and commission|commission income|fee[- ]based income",
    "credit_cost": r"credit cost",
    "slippage": r"slippage",
    "branches": r"\bbranch(?:es)?\b",
    "atms": r"\batms?\b",
    "employees": r"\bemployee(?:s|[’']s)?\b|headcount|workforce|\bstaff\b",
    "market_share": r"market share",
    "total_assets": r"total assets|balance sheet size",
    "net_worth": r"net worth|shareholders'? (?:funds|equity)",
    "rwa": r"risk[- ]weighted assets|\brwas?\b",
    "market_cap": r"market capitali[sz]ation|market cap\b",
    "remuneration": r"remuneration|salary|compensation",
    "complaints": r"complaints?",
    "emissions": r"emissions?",
    "csr": r"\bcsr\b|corporate social responsibility",
}
_METRIC_RE = {k: re.compile(v, re.I) for k, v in METRICS.items()}


def metrics_in(text: str) -> set[str]:
    t = normalise_text(text)
    found = {k for k, rx in _METRIC_RE.items() if rx.search(t)}
    # "CASA ratio" also contains "CASA"; it is not CASA deposits unless that is stated separately
    return found


_RATIO_Q_RE = re.compile(r"\bratio\b|\bmargin\b|\bpercentage\b|\bper ?cent\b|\bshare of\b|\(%\)|\brate\b", re.I)
_RATIO_A_RE = re.compile(r"%|per ?cent|percent|\bratio\b|\btimes\b|\d\s?x\b|\bbps\b|basis points", re.I)


def check_metric_match(instruction: str, response: str) -> list[str]:
    qi = metrics_in(instruction)
    ra = metrics_in(response)
    errs = []
    if qi and ra and not qi <= ra:          # the answer names metrics, but not the one asked for
        errs.append("metric_mismatch")
    elif _RATIO_Q_RE.search(instruction) and not _RATIO_A_RE.search(response) and qi & {
            "casa_ratio", "nim", "gross_npa", "net_npa", "pcr", "capital_adequacy", "cet1", "lcr", "nsfr", "roa",
            "roe", "cost_to_income", "market_share"}:
        errs.append("metric_mismatch")
    return errs


# ---------------------------------------------------------------------------------------------------------------
# comparative / trend claims
# ---------------------------------------------------------------------------------------------------------------
_UP = r"increas\w*|\brose\b|\brisen\b|\brise[sn]?\b|\bgrew\b|\bgrown\b|\bhigher\b|\bup\s+(?:by|from)\b|\bjump\w*|surg\w*|expan\w*|\bgain(?:ed|s)?\b|doubl\w*|\babove\b"
_DOWN = r"decreas\w*|declin\w*|\bfell\b|\bfall(?:en|s|ing)?\b|\blower\b|\bdown\s+(?:by|from)\b|reduc\w*|\bdrop\w*|contract\w*|moderat\w*|\bbelow\b"
_NEUTRAL = r"\bgrowth\b|\bgrowing\b|\bchang\w*|compared\s+(?:with|to)|\bas\s+against\b|\bvis-[àa]-vis\b|\bvs\.?\b|\bversus\b|" \
           r"\bimprov\w*|\bdeteriorat\w*|\bover\s+the\s+(?:previous|last|preceding)\s+year\b"
_YOY = r"year[- ]on[- ]year|\by-?o-?y\b|\b(?:previous|last|prior|preceding)\s+(?:financial\s+)?year\b|\bover\s+fy\s?'?\d{2,4}\b|" \
       r"\bcompared\s+(?:with|to)\b|\bas\s+against\b|\bvs\.?\b|\bversus\b|\ba\s+year\s+(?:ago|earlier)\b"
_FROM_TO = r"\bfrom\b[^.;\n]{0,60}?\bto\b"
_UP_RE, _DOWN_RE, _NEUTRAL_RE = re.compile(_UP, re.I), re.compile(_DOWN, re.I), re.compile(_NEUTRAL, re.I)
_YOY_RE, _FROM_TO_RE = re.compile(_YOY, re.I), re.compile(_FROM_TO, re.I)


def _cues(text: str) -> dict[str, bool]:
    t = normalise_text(text)
    return {"up": bool(_UP_RE.search(t)), "down": bool(_DOWN_RE.search(t)), "neutral": bool(_NEUTRAL_RE.search(t)),
            "yoy": bool(_YOY_RE.search(t)), "from_to": bool(_FROM_TO_RE.search(t))}


_SRC_SENT_SPLIT = re.compile(r"(?<=[\w%)][.!?])\s+(?=[A-Z₹\d])|[•\uf0b7\u25aa\u2022]")
_SENT_SPLIT = re.compile(r"\n+|(?<=[.;])\s+(?=[A-Z₹-])")


def claim_sentences(response: str) -> str:
    """Sentences/bullets that state data (contain a figure, a year/FY or a period phrase). General definitions
    ("higher-risk assets get higher weights") are not claims about the report and are not checked."""
    keep = []
    for sent in _SENT_SPLIT.split(response):
        if any(True for _ in extract_mentions(sent)) or _YOY_RE.search(normalise_text(sent)):
            keep.append(sent)
    return "\n".join(keep)


def _supporting_segments(response: str, source: str) -> str:
    """The source statements (sentences / table blocks) that contain at least one of the response's figures. A
    comparative claim must be stated THERE, not merely somewhere else in the chunk."""
    keys = {m.key for m in extract_mentions(response) if m.kind == "value"}
    segs = [seg for seg in _SRC_SENT_SPLIT.split(normalise_text(source))
            if keys & {m.key for m in extract_mentions(seg, strip_bullets=False, drop_source_line=False)
                       if m.kind == "value"}]
    return "\n".join(segs) if segs else source


def check_comparative_claims(response: str, source: str) -> list[str]:
    claims = claim_sentences(response)
    r, s = _cues(claims), _cues(_supporting_segments(claims, source))
    claims = r["up"] or r["down"] or r["neutral"] or r["yoy"] or r["from_to"]
    if not claims:
        return []
    src_any = any(s.values())
    errs = []
    if not src_any:
        errs.append("unsupported_comparative")
    elif r["yoy"] and not (s["yoy"] or s["from_to"]):
        errs.append("unsupported_comparative")      # a year-on-year claim the source never makes
    if src_any:
        if r["up"] and not (s["up"] or s["neutral"] or s["from_to"]) and s["down"]:
            errs.append("unsupported_direction")
        if r["down"] and not (s["down"] or s["neutral"] or s["from_to"]) and s["up"]:
            errs.append("unsupported_direction")
        if (r["up"] or r["down"]) and not (s["up"] or s["down"] or s["neutral"] or s["from_to"]):
            errs.append("unsupported_comparative")
    return sorted(set(errs))


# ---------------------------------------------------------------------------------------------------------------
# targets / goals / projections reported as actuals
# ---------------------------------------------------------------------------------------------------------------
_TARGET = (r"\bby\s+(?:fiscal|fy|the\s+end\s+of\s+fy|financial\s+year|march)\s?'?\s?(?:20)?\d{2}\b|\bby\s+20\d{2}\b|"
           r"\btarget(?:s|ed|ing)?\b|\baim(?:s|ed|ing)?\s+(?:to|at)\b|\bgoals?\b|\bplan(?:s|ned)?\s+to\b|"
           r"\bexpect(?:s|ed)?\s+to\b|\b(?:is|are)\s+expected\b|\bprojected\b(?!\s+unit\s+credit)|\bprojections?\b|"
           r"\benvisag\w*|\baspir\w*|\bambitions?\b|\bguidance\b|\bintends?\s+to\b|\bwill\s+(?:reach|achieve|grow|increase|expand)\b|"
           r"\bto\s+reach\b|\bpledg\w*|\bcommit(?:ted|ment)?\s+to\b|\bforecast\w*|\bestimated\s+to\b")
_TARGET_RE = re.compile(_TARGET, re.I)


def _target_figure_keys(source: str, window: int = 80) -> set[str]:
    """Number keys that, everywhere they occur in the source, are within `window` chars of target language."""
    t = normalise_text(source)
    by_key: dict[str, list[bool]] = {}
    for m in extract_mentions(t, strip_bullets=False, drop_source_line=False):
        if m.kind != "value" or (sum(ch.isdigit() for ch in m.key) < 2 and not (m.unit or m.currency)):
            continue                     # single digits ("Tier 1", list numbers) are not reported figures
        ctx = t[max(0, m.start - window): m.start + len(m.raw) + window]
        by_key.setdefault(m.key, []).append(bool(_TARGET_RE.search(ctx)))
    return {k for k, flags in by_key.items() if flags and all(flags)}


def check_target_language(instruction: str, response: str, source: str) -> list[str]:
    asks_target = bool(_TARGET_RE.search(normalise_text(instruction)))
    if asks_target:
        return []
    if _TARGET_RE.search(normalise_text(response)):
        return ["target_as_actual"]
    resp_keys = {m.key for m in extract_mentions(response) if m.kind == "value"
                 and (sum(ch.isdigit() for ch in m.key) >= 2 or m.unit or m.currency)}
    if resp_keys & _target_figure_keys(source):
        return ["target_as_actual"]
    return []


_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?"
_DATE_RE = re.compile(r"\b\d{1,2}(?:st|nd|rd|th)?\s+" + _MONTH + r",?\s+\d{4}\b|\b" + _MONTH +
                      r"\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}\b", re.I)


def figure_keys(text: str) -> set[str]:
    """Keys of reported figures, ignoring dates such as "April 1, 2023" / "31st March, 2024"."""
    return {m.key for m in extract_mentions(_DATE_RE.sub(" ", normalise_text(text))) if m.kind == "value"}


def check_comparison_figures(task_category: str, response: str) -> list[str]:
    """A `comparison` answer must contain two distinct figures (dates excluded) AND actually compare (a trend or
    comparison cue: increased/decreased/compared with/from … to/y-o-y …)."""
    if task_category != "comparison":
        return []
    errs = []
    if len(figure_keys(response)) < 2:
        errs.append("comparison_without_two_figures")
    if not any(_cues(response).values()):
        errs.append("comparison_without_comparison")
    return errs


_UPW = r"(?:increas\w*|rose|risen|rise|grew|grown|higher|up|jump\w*|expan\w*|improv\w*)"
_DOWNW = r"(?:decreas\w*|declin\w*|fell|fallen|lower|down|reduc\w*|drop\w*|contract\w*)"
_NUMU = r"(?:~|about\s+|approximately\s+|around\s+|over\s+|nearly\s+)?(₹\s*)?(\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*(%|crores?|lakhs?|billions?|millions?|bps)?"
# "<dir> (by ...)? from A ... to B"   and   "B ... <dir> from A"
_DIR_FROM_TO = re.compile(r"\b(" + _UPW + "|" + _DOWNW + r")\b[^.;\n]{0,40}?\bfrom\s+" + _NUMU + r"[^.;\n]{0,80}?\bto\s+" + _NUMU, re.I)
_B_DIR_FROM_A = re.compile(_NUMU + r"[^.;\n]{0,80}?\b(?:an?\s+)?(" + _UPW + "|" + _DOWNW + r")\b(?:\s+of\s+[^.;\n]{0,30}?)?\s+from\s+" + _NUMU, re.I)


_FY_LABEL_RE = re.compile(r"\b(?:FY|fiscal(?:\s+year)?)\s?'?(?:19|20)?\d{2}(?:\s?-\s?(?:19|20)?\d{2})?\b|"
                          r"\b(?:19|20)\d{2}\s?-\s?(?:19|20)?\d{2}\b|\b(?:19|20)\d{2}\b(?![,.]\d|\s*(?:%|crore|lakh|"
                          r"billion|million|bps))", re.I)


def _strip_periods(text: str) -> str:
    """Blank out dates, FY labels and years, so that direction patterns only see reported figures."""
    return _FY_LABEL_RE.sub(" ", _DATE_RE.sub(" ", text))


def _num(x: str) -> float:
    return float(x.replace(",", ""))


def _norm_unit(u: str | None) -> str:
    return (u or "").lower().rstrip("s")


def check_direction_consistency(response: str) -> list[str]:
    """'increased from A to B' needs B > A; 'decreased from A to B' needs B < A (same unit). Only compares two
    printed figures; no new number is created. "improved" is treated as 'up' only for non-NPA/cost metrics."""
    t = _strip_periods(normalise_text(response))
    bad = False
    for m in _DIR_FROM_TO.finditer(t):
        word, a, ua, b, ub = m.group(1), m.group(3), m.group(4), m.group(6), m.group(7)
        bad |= _inconsistent(word, a, ua, b, ub, t)
    for m in _B_DIR_FROM_A.finditer(t):
        b, ub, word, a, ua = m.group(2), m.group(3), m.group(4), m.group(6), m.group(7)
        bad |= _inconsistent(word, a, ua, b, ub, t)
    return ["comparative_direction_contradicts_figures"] if bad else []


def _inconsistent(word, a, ua, b, ub, text) -> bool:
    if _norm_unit(ua) and _norm_unit(ub) and _norm_unit(ua) != _norm_unit(ub):
        return False                                   # different units: not comparable here
    w = word.lower()
    if w.startswith("improv"):
        if re.search(r"npa|non-performing|cost|slippage|credit cost", text, re.I):
            return False                               # "improved" can mean lower for these: ambiguous, skip
        up = True
    else:
        up = bool(re.fullmatch(_UPW, w, re.I))
    va, vb = _num(a), _num(b)
    return (up and not vb > va) or ((not up) and not vb < va)




def check_comparison_colocated(task_category: str, response: str, source: str) -> list[str]:
    """A comparison's figures must come from the same source statement (sentence or table block): at least one
    pair of distinct response figures must occur together in one source segment."""
    if task_category != "comparison":
        return []
    keys = sorted(figure_keys(response))
    if len(keys) < 2:
        return []                                      # handled by comparison_without_two_figures
    segs = [{m.key for m in extract_mentions(seg, strip_bullets=False, drop_source_line=False) if m.kind == "value"}
            for seg in _SRC_SENT_SPLIT.split(normalise_text(source))]
    ks = set(keys)
    return [] if any(len(ks & seg) >= 2 for seg in segs) else ["compared_figures_not_from_same_statement"]


_QUANT_Q_RE = re.compile(r"\bhow (?:much|many)\b|\bwhat (?:was|is|were|are) the (?:total |aggregate |overall )?"
                         r"(?:amount|number|percentage|value|ratio|rate|share|size|count|level|figure|balance|limit)\b|"
                         r"\bwhat percentage\b|\bwhat value\b|\bwhat (?:amount|number)\b", re.I)


def check_quantitative_answer(instruction: str, response: str) -> list[str]:
    """A question asking for a quantity (how much / how many / what percentage / what value ...) must be answered
    with at least one figure; "a certain percentage" or "does not report a specific value" is a non-answer."""
    core = _REPAIR_PREFIX_RE.sub("", instruction.strip())
    if not _QUANT_Q_RE.search(core):
        return []
    vals = [m for m in extract_mentions(response) if m.kind == "value"]
    return [] if vals else ["quantitative_question_without_figure"]


_REPAIR_PREFIX_RE = re.compile(r"^For [^,]{3,80} annual report, ", re.I)
_REQUEST_WORDS = {"what", "how", "which", "who", "when", "why", "where", "did", "does", "do", "is", "was", "were", "are",
                  "has", "have", "can", "could", "would", "will", "should", "in", "according", "under", "as", "by",
                  "for", "from", "describe", "summarise", "summarize", "provide", "explain", "give", "list", "outline",
                  "identify", "compare", "please", "briefly", "highlight", "mention", "discuss"}


def check_instruction_is_request(instruction: str) -> list[str]:
    """The instruction must be a question (ends with '?') or start with a question word / request verb."""
    core = _REPAIR_PREFIX_RE.sub("", instruction.strip())
    first = re.sub(r"[^a-z]", "", core.split(" ", 1)[0].lower()) if core else ""
    return [] if core.endswith("?") or first in _REQUEST_WORDS else ["instruction_not_a_question"]


QUALITY_CODES = ["instruction_not_a_question", "metric_mismatch", "unsupported_comparative", "unsupported_direction",
                 "comparative_direction_contradicts_figures", "compared_figures_not_from_same_statement",
                 "target_as_actual", "comparison_without_two_figures", "comparison_without_comparison",
                 "quantitative_question_without_figure"]


def quality_failures(rec: dict[str, Any], body: str) -> list[str]:
    """All Phase C quality checks for an answerable record (body = response without the source line)."""
    if rec.get("task_category") == "abstention":
        return []
    ins, ctx = rec.get("instruction") or "", rec.get("context") or ""
    errs = check_instruction_is_request(ins)
    errs += check_metric_match(ins, body)
    errs += check_comparative_claims(body, ctx)
    errs += check_direction_consistency(body)
    errs += check_comparison_colocated(rec.get("task_category", ""), body, ctx)
    errs += check_target_language(ins, body, ctx)
    errs += check_comparison_figures(rec.get("task_category", ""), body)
    errs += check_quantitative_answer(ins, body)
    return sorted(set(errs))
