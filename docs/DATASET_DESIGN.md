# Dataset design: sources, leakage exclusion, task categories, prompts, checks

Status: the design, the leakage-filtered source export and the generation plan are **done** (Phase A).
The dataset itself is **PENDING — not yet run** (generated in Colab, Phase B1; validated in Phase C).

## 1. Source documents

* 20 annual reports of five Indian banks (SBI, HDFC Bank, ICICI Bank, Axis Bank, Kotak Mahindra Bank;
  FY2023–FY2026), owner-supplied, processed by the separate RAG project `~/Desktop/bank-annual-report-rag`.
* This project only **reads** that project's exports (`scripts/import_rag_sources.py`); nothing there is modified
  or executed:
  * `data/processed/chunks/mpnet_c500.jsonl` — 16,128 chunks of ~500 tokens (75 overlap), each with `doc_id`,
    `company`, `financial_year`, `fy_label`, `filename`, `page_start`/`page_end`/`pages` (1-based physical PDF pages),
    `flags` (e.g. `table_like`), `units`, `text`;
  * `data/processed/pages.jsonl` — only the 37 benchmark gold pages are read (for leakage checks and evaluation);
  * `data/benchmark/questions.json` — the 20-question benchmark (gold answers **NEEDS HUMAN VERIFICATION**);
  * `results/answers/mpnet_1000_5_on_dense.jsonl` — saved RAG answers of the RAG default configuration, plus the
    texts of the chunks its generator saw (from `mpnet_c1000.jsonl`).
* Copies land in `data/source/`, `data/rag/` (git-ignored) and `data/benchmark/questions.json` (committed, as in the
  RAG project). Extracted report text is never committed.

### Import interface for other corpora

Any corpus can replace the RAG export: write a JSONL file with one chunk per line containing at least
`chunk_id, doc_id, company, financial_year, fy_label, filename, page_start, page_end, pages, text`
(`finllm.source_import.CHUNK_REQUIRED`; optional `chunk_index, flags, units`), and point `rag_files.chunks` in
`configs/data.yaml` at it. `doc_id` must start with a bank code followed by `_` (e.g. `axis_fy2025`), which the
leakage rules use to identify "same bank". A synthetic demonstration dataset for pipeline tests is in
`data/demo/demo_dataset.json` (fictional "Demo Bank", FY2099; every context starts with "SYNTHETIC TEST DOCUMENT").

## 2. Leakage exclusion (before generation)

The held-out evaluation reuses the RAG benchmark so that base model, fine-tuned model and RAG are compared on the
same questions. A chunk is excluded from generation if (`finllm.leakage.LeakageIndex`):

| Rule | Meaning | Chunks hit (measured) |
|---|---|---|
| `gold_page` | covers one of the 37 gold evidence pages | 113 |
| `near_duplicate` | word 5-gram containment ≥ 0.5 (either direction) with any gold page — repeated paragraphs, next year's report | 88 |
| `gold_quote` | contains a gold evidence quote (whitespace/case-normalised) | 44 |
| `answer_figure` | same bank as a benchmark question and contains one of its answer figures (≥ 3 digits) | 462 |
| `answer_string` | same bank and contains a required answer string (the two dates) | 490 |

A chunk can hit several rules: **1,000 unique chunks** were excluded for leakage. Rules 4–5 are deliberately
conservative — e.g. SBI's FY2026 net profit appears on many pages, and the HDFC merger date "July 1, 2023" appears
throughout HDFC's reports. One over-conservative key is known and accepted: ICICI's key `100` comes from the
reference answer's explanation "₹1 billion = ₹100 crore"; it only removes more ICICI chunks.

Quality filters afterwards: 128 chunks with `low_text/empty_text/image_only/garbled_glyphs` flags, 22 exchange cover
letters, 6,606 chunks with no eligible task (too few numbers with units). **8,372 chunks remain eligible.**
Tests: `tests/test_leakage.py` (synthetic cases for every rule + a check of all real eligible chunks and the plan).
The same leakage check is applied again to every final record (context + response + instruction) in Phase C.

## 3. Candidate selection (generation plan)

`scripts/build_generation_plan.py` (seed 42) picks **660 candidates** for a 300–500 target, because the automatic
checks are expected to reject many:

| Category | Candidates | Eligible chunks | What the teacher writes |
|---|---|---|---|
| `fact_extraction` | 220 | 4,110 | one reported figure with unit, period, basis |
| `comparison` | 140 | 2,864 | two printed figures (periods/segments) + direction; a rate only if printed |
| `unit_interpretation` | 80 | 6,750 | which unit/basis a figure is stated in, quoting it exactly (table chunks) |
| `summary` | 110 | 5,329 | 2–4 bullet points of reported facts |
| `terminology` | 110 | 1,558 | explain a banking term found in the chunk (CASA, NIM, GNPA, PCR, CRAR, LCR …) + reported value |
| `abstention` | derived in Phase C | — | question paired with an excerpt that does not answer it (no teacher) |

* Stratified: 32–34 candidates per report (all 20 reports).
* Selected chunks of a report are ≥ 2 chunk indices apart (chunks overlap by 75 tokens).
* Machine-extracted tables (`table_like`) are only used for `unit_interpretation`: their column/year alignment
  can be wrong (RAG project limitation), so facts with years are taken from narrative text.

## 4. Teacher prompt (`src/finllm/prompts.py`, version `gen-v1`)

Teacher: **Qwen/Qwen2.5-7B-Instruct** (Apache-2.0, not gated, revision `a09a3545…`), 4-bit NF4, greedy decoding.
System prompt (verbatim):

```
You write training data for a financial question-answering assistant.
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
{"instruction": "<the question>", "response": "<the answer>"}
```

The user message gives bank, report year, detected units, whether the chunk contains tables, the category's task
description (`TEACHER_TASKS`) and the excerpt.

**Knowledge-distillation disclosure.** Questions and answers are written by a 7B teacher and used to train a 1.5B
student: this is knowledge distillation. The student learns the teacher's phrasing, its definitions of terms
(terminology answers use the teacher's general knowledge), and any teacher error that survives the automatic checks.
The teacher is the same model family (Qwen2.5-7B) as the RAG project's generator.

## 5. Record schema (`src/finllm/schema.py`)

```json
{"id": "...", "instruction": "...", "context": "<chunk text>", "response": "<answer>\n\nSource: Axis Bank Annual Report 2022-23, PDF pp. 84-86",
 "source": {"doc_id", "company", "financial_year", "fy_label", "filename", "page_start", "page_end", "pages", "chunk_id"},
 "task_category": "fact_extraction", "term": null, "verification_status": "auto-checked | failed-check",
 "checks": {"failures": [...], "numbers": {...}}, "generation": {"teacher", "prompt_version", "raw_output", ...},
 "split": "train | validation | test", "synthetic": false}
```

The `Source:` line is appended **from metadata**, never generated. `verification_status` is never "verified":
nothing is reviewed by a human.

## 6. Automatic checks (`src/finllm/validation.py`)

| Check | Rejects |
|---|---|
| parse | no JSON object, missing/empty keys, output truncated at `max_new_tokens` |
| fields | any missing required field or source sub-field |
| format | chat/JSON artefacts, "Sure…", `[S1]`, self-added page citations; response length (20–900 chars, summaries ≤ 1,400); summaries not 2–4 `- ` bullets; question refers to "the excerpt"; question without bank name or financial year; teacher declining ("does not contain…") in an answerable category; terminology answer not mentioning its term |
| numbers | any response number not printed in the chunk **with the same unit** (crore ≠ billion ≠ lakh crore; rounding, conversion and computed differences are rejected; Indian/Western digit grouping is treated as equal); years/FY labels not in the chunk or the report's FY; numbers in the question not in the chunk |
| source | inconsistent pages, chunk id not of that document, context ≠ the source chunk text |
| leakage | the five rules of section 2, on context + question + response |
| duplicates | exact (normalised) duplicate questions; near-duplicates (word 3-gram Jaccard ≥ 0.85, same report) |
| splits | document-level split; shared documents/chunks/questions or cross-split near-duplicates (5-gram Jaccard ≥ 0.6 on question + context) are removed from train |

If fewer than 300 records pass, the real number is reported; the checks are not loosened.

## 7. Splits

Document-level (`configs/data.yaml`): validation = `hdfc_fy2023`, `icici_fy2024`; test = `axis_fy2025`,
`kotak_fy2024`; the 16 other reports train. The *internal* test split measures behaviour on unseen reports; the
*held-out benchmark* (20 questions) is the cross-system comparison. Abstention examples take the split of their
excerpt's report.
