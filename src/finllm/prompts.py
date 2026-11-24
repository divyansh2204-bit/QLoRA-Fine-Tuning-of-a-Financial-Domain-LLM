"""Prompts: teacher prompts for dataset generation, and the student chat format used in training AND inference.

Keeping the student format in one place guarantees that training, baseline evaluation and fine-tuned evaluation
see byte-identical prompts.
"""
from __future__ import annotations

from typing import Any

from .schema import context_header

PROMPT_VERSION = "gen-v1"

# --------------------------------------------------------------------------------------------------------------
# Student (the model that is fine-tuned)
# --------------------------------------------------------------------------------------------------------------

STUDENT_SYSTEM = (
    "You are a careful financial analyst answering questions about Indian banks' annual reports. "
    "When excerpts are provided, use only them. Copy figures exactly as written, with the unit the report uses "
    "(for example ₹ crore, ₹ billion, ₹ '000, %). Do not convert units, round or calculate new figures. "
    "Say whether a figure is standalone or consolidated when the report says so. "
    "If the excerpts do not contain the answer, or no excerpt is given and you do not know the reported figure, "
    "say so instead of guessing. Be concise."
)


def build_student_messages(instruction: str, contexts: list[dict[str, Any]] | None = None,
                           response: str | None = None) -> list[dict[str, str]]:
    """Chat messages for the student.

    contexts: list of {"header": str, "text": str}; empty/None = closed-book (question only).
    response: if given, appended as the assistant turn (training); omitted for generation.
    """
    if contexts:
        if len(contexts) == 1:
            ctx = f"Excerpt — {contexts[0]['header']}:\n\"\"\"\n{contexts[0]['text'].strip()}\n\"\"\""
        else:
            ctx = "\n\n".join(f"Excerpt {i} — {c['header']}:\n\"\"\"\n{c['text'].strip()}\n\"\"\""
                              for i, c in enumerate(contexts, 1))
        user = f"{ctx}\n\nQuestion: {instruction.strip()}"
    else:
        user = f"Question: {instruction.strip()}"
    msgs = [{"role": "system", "content": STUDENT_SYSTEM}, {"role": "user", "content": user}]
    if response is not None:
        msgs.append({"role": "assistant", "content": response.strip()})
    return msgs


def record_to_messages(rec: dict[str, Any], with_response: bool = True) -> list[dict[str, str]]:
    ctx = [{"header": context_header(rec["source"]), "text": rec["context"]}] if rec.get("context") else []
    return build_student_messages(rec["instruction"], ctx, rec["response"] if with_response else None)


# --------------------------------------------------------------------------------------------------------------
# Teacher (dataset generation, notebook 01)
# --------------------------------------------------------------------------------------------------------------

TEACHER_SYSTEM = """You write training data for a financial question-answering assistant.
You are given ONE excerpt from an Indian bank's annual report. Write ONE question and its answer for the task described.

Hard rules:
1. Use ONLY information stated in the excerpt. No outside knowledge.
2. Every number in the answer must be copied exactly as printed in the excerpt, with the SAME unit
   (₹ crore, ₹ billion, ₹ lakh, ₹ million, ₹ thousand / '000, %, bps). Never convert units, never round,
   never calculate new numbers (no differences, sums, ratios or growth rates) unless that exact number is printed.
3. The question must be self-contained: name the bank and the financial year (for example "FY2023-24").
   Do not refer to "the excerpt", "the passage" or "the text" in the question.
4. If the excerpt says standalone or consolidated, say which one in the answer.
5. Tables were machine-extracted and their columns may be misaligned. If you cannot tell with certainty which
   year or column a table number belongs to, use a fact from the narrative text instead.
6. Answer in plain English, 1-4 sentences, unless the task asks for bullet points. No citations, no page
   numbers, no preamble such as "Sure" or "According to the excerpt".

Output exactly one JSON object and nothing else:
{"instruction": "<the question>", "response": "<the answer>"}"""

TEACHER_TASKS: dict[str, str] = {
    "fact_extraction": (
        "Ask for ONE specific figure the excerpt reports (for example net profit, deposits, advances, a ratio), "
        "for a stated period. The answer gives the figure with its exact unit and period, and the basis "
        "(standalone/consolidated) if stated."),
    "comparison": (
        "Ask how ONE metric changed between two periods (or differs between two segments) when BOTH figures are "
        "printed in the excerpt. The answer states both figures with units and the direction (increased / "
        "decreased). Include a growth rate only if that exact rate is printed in the excerpt."),
    "unit_interpretation": (
        "Ask in what unit and on what basis one reported figure is stated (₹ crore, ₹ billion, ₹ '000 / "
        "thousands, %; standalone or consolidated). The answer quotes the figure exactly as printed and names "
        "the unit and basis the excerpt states. Do not convert it to another unit."),
    "summary": (
        "Ask for a short summary of the key reported facts in this part of the bank's annual report for that "
        "financial year. The answer is 2-4 bullet points, each starting with '- ', each a fact from the excerpt "
        "(numbers copied exactly with units)."),
    "terminology": (
        "Ask what the term '{term}' means and what value the bank reports for it (if the excerpt reports one). "
        "The answer first explains the term in one or two sentences in general banking terms WITHOUT any numbers, "
        "then gives the value(s) the excerpt reports, copied exactly with units. If the excerpt reports no value "
        "for the term, explain the term and say how the excerpt uses it."),
}


# --------------------------------------------------------------------------------------------------------------
# gen-v2 (Phase C regeneration of the items that failed round 1). Each new rule targets a measured round-1 failure
# (results/dataset/round1_report.md): missing bank/FY in the question (370 items before repair), answers shorter
# than one sentence (79), nested JSON (42), questions about "this part"/"the excerpt" (48), comparisons that the
# excerpt does not state or whose direction contradicts the figures, targets reported as actuals, declined answers.
# --------------------------------------------------------------------------------------------------------------
PROMPT_VERSION_V2 = "gen-v2"

TEACHER_SYSTEM_V2 = """You write training data for a financial question-answering assistant.
You are given ONE excerpt from an Indian bank's annual report. Write ONE question and its answer for the task described.

Hard rules:
1. Use ONLY information stated in the excerpt. No outside knowledge.
2. Every number in the answer must be copied exactly as printed in the excerpt, with the SAME unit
   (₹ crore, ₹ billion, ₹ lakh, ₹ million, ₹ thousand / '000, %, bps). Never convert units, never round,
   never calculate new numbers (no differences, sums, ratios or growth rates) unless that exact number is printed.
3. The question MUST contain the bank name and the financial year exactly as given in "Use in the question"
   (pattern: "What was <bank>'s <metric> in <financial year>?"). A question without both is rejected.
4. Ask about ONE specific, named metric or fact. Never ask about "this part", "this section", "the excerpt",
   "the passage", "the text" or "the report" in general, and do not use a title as the question.
5. The answer is a complete sentence (at least 8 words) that names the metric, the figure with its unit, and the
   period; say standalone or consolidated if the excerpt says so. Answer the metric that was asked, not a related one
   (a question about a ratio must be answered with that ratio, not with the growth of a related amount).
6. Only state an increase, decrease, growth or comparison with a previous year if the excerpt states it in the same
   sentence or table as the figures. The direction must agree with the figures (from A to a smaller B is a
   decrease, from A to a larger B is an increase).
   Never add "an increase from the previous year" or similar on your own.
7. Do not report targets, plans, projections or limits approved for the future ("by fiscal <year>", "target", "aim",
   "expected to") as if they were achieved values. Ask about a target only if the question explicitly asks for the
   target, and call it a target in the answer.
8. Choose a question the excerpt clearly answers. Never answer "not provided", "not stated" or "does not contain".
9. Tables were machine-extracted and their columns may be misaligned. If you cannot tell with certainty which
   year or column a table number belongs to, use a fact from the narrative text instead.
10. No citations, no page numbers, no preamble such as "Sure" or "According to the excerpt".

Output exactly one flat JSON object whose two values are plain strings, and nothing else:
{"instruction": "<the question>", "response": "<the answer>"}"""

TEACHER_TASKS_V2: dict[str, str] = {
    "fact_extraction": (
        "Ask for ONE specific reported figure (for example net profit, deposits, advances, a ratio, a count) for a "
        "stated period. The answer is one or two sentences giving the figure with its exact unit and period, and the "
        "basis (standalone/consolidated) if stated."),
    "comparison": (
        "Ask how ONE metric changed between two periods, using a pair of figures for the SAME metric that the excerpt "
        "prints in the same sentence or the same table row together with both periods. The answer states both "
        "figures with units and periods and the direction (increased / decreased), which must agree with the figures. "
        "Include a growth rate only if that exact rate is printed."),
    "unit_interpretation": (
        "Ask in what unit and on what basis one NAMED line item of the excerpt is "
        "stated in the bank's annual report for that year. The answer quotes the figure exactly as printed and names "
        "the unit and basis the excerpt states (₹ crore, ₹ billion, ₹ '000 / thousands, %; standalone or "
        "consolidated). Do not convert it."),
    "summary": (
        "Ask for a short summary of ONE named topic of the excerpt (pattern: \"Summarise <bank>'s <topic> in "
        "<financial year>.\"). The answer is 2-4 bullet points, each on its own line starting with '- ', "
        "each a reported fact from the excerpt (numbers copied exactly with units), and nothing else."),
    "terminology": (
        "If the excerpt reports a value for '{term}': ask what the term means and what value the bank reports for it; "
        "the answer first explains the term in one or two sentences in general banking terms WITHOUT any numbers, then "
        "gives the value(s) the excerpt reports, copied exactly with units. If the excerpt reports NO value for it: "
        "ask only what the term means and how the bank uses it in that year's report (do not ask for a value), and "
        "answer without saying that a value is missing."),
}

TEACHER_PROMPTS = {PROMPT_VERSION: (TEACHER_SYSTEM, TEACHER_TASKS), PROMPT_VERSION_V2: (TEACHER_SYSTEM_V2, TEACHER_TASKS_V2)}


def build_teacher_messages(item: dict[str, Any]) -> list[dict[str, str]]:
    """item: a generation-plan row (chunk text + metadata + task_category [+ term] [+ prompt_version])."""
    version = item.get("prompt_version") or PROMPT_VERSION
    system, tasks = TEACHER_PROMPTS[version]
    if version == PROMPT_VERSION_V2:
        return _teacher_messages_v2(item, system, tasks)
    task = TEACHER_TASKS[item["task_category"]].format(term=item.get("term") or "")
    units = ", ".join(item.get("units") or []) or "not detected"
    table = "yes (machine-extracted; columns may be misaligned)" if item.get("is_table") else "no"
    user = (f"Bank: {item['company']}\n"
            f"Annual report: {item['fy_label']} ({item['financial_year']})\n"
            f"Units mentioned in the excerpt: {units}\n"
            f"Contains tables: {table}\n"
            f"Task: {task}\n\n"
            f"Excerpt:\n\"\"\"\n{item['text'].strip()}\n\"\"\"\n\n"
            f"Return the JSON object now.")
    return [{"role": "system", "content": TEACHER_SYSTEM}, {"role": "user", "content": user}]


def _teacher_messages_v2(item: dict[str, Any], system: str, tasks: dict[str, str]) -> list[dict[str, str]]:
    task = tasks[item["task_category"]].format(term=item.get("term") or "")
    units = ", ".join(item.get("units") or []) or "not detected"
    table = "yes (machine-extracted; columns may be misaligned)" if item.get("is_table") else "no"
    user = (f"Bank: {item['company']}\n"
            f"Annual report: {item['fy_label']} ({item['financial_year']})\n"
            f"Use in the question: \"{item['company']}\" and \"{item['financial_year']}\"\n"
            f"Units mentioned in the excerpt: {units}\n"
            f"Contains tables: {table}\n"
            f"Task: {task}\n\n"
            f"Excerpt:\n\"\"\"\n{item['text'].strip()}\n\"\"\"\n\n"
            f"Return the flat JSON object now.")
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]
