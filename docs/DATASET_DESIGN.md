# Dataset design: sources, leakage exclusion, task categories, prompts, checks

Status: the design, the leakage-filtered source export and the generation plan are **done** (Phase A).
The dataset was generated in Colab (two rounds) and validated in Phase C: **468 examples** (§9, §9.1, §10).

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
  RAG project). Apart from the 38 short evidence quotes (~2,000 characters) in that benchmark file, no report text is
  committed.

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

## 8. Phase C, round 1 (measured 2026-11-25)

Input: `results/colab/generation/generation_outputs_20261124_192208.zip` — 660/660 items generated by
Qwen2.5-7B-Instruct (revision `a09a3545…`, 4-bit NF4, greedy, prompt `gen-v1`) on a Colab T4 in 2,139 s
(2 sessions; plan SHA-256 identical to the local plan). 44 outputs were not parseable (42 of them summaries whose
answer was nested as `{"response": {"response": …}}`), 1 was truncated.

### 8.1 Disclosed repair (instruction only)

Items whose **only** failures are `instruction_missing_bank` and/or `instruction_missing_fy` get the bank name and
financial year from **their own source metadata** prefixed to the instruction (`src/finllm/repair.py`):
"How did the retail loan book change year-over-year?" → "For Axis Bank's FY2025 annual report, how did the retail
loan book change year-over-year?". Responses are never changed. Each repaired record carries
`repaired_fields: ["instruction"]`, `original_instruction` and `repair` (version, reasons). After the repair **all
checks are re-run on every item**. Result: **145 instructions repaired; all 145 then passed every check.**
The nested-JSON summaries were *not* unwrapped (not part of the authorised repair); they are regenerated instead.

### 8.2 Quality checks added in Phase C (`src/finllm/quality.py`)

Number grounding alone is not enough. Added after inspecting the round-1 outputs:

| Code | Rejects |
|---|---|
| `metric_mismatch` | answer names a metric, but not the one asked (asked CASA ratio, answered CASA deposit growth); ratio question with no ratio in the answer |
| `unsupported_comparative` | trend/comparison claim ("increased", "year-on-year", "an increase from the previous year") with no such wording in the **source statements that contain the answer's figures** |
| `unsupported_direction` | answer says up/down, the supporting source statements only say the opposite |
| `comparative_direction_contradicts_figures` | "increased from 9.2% to 6.5%", "decreased from ₹39.02 crore to ₹45.99 crore" |
| `compared_figures_not_from_same_statement` | two different metrics presented as one changing (92% attendance vs 97% confidence) |
| `comparison_without_two_figures` / `comparison_without_comparison` | a comparison item with < 2 figures (dates excluded; "11% to 11%") or that compares nothing |
| `target_as_actual` | targets / plans / projections ("by fiscal 2026", "target", "aim", "expected to") reported as achieved values, unless the question asks about the target; accounting terms (expected credit loss, projected unit credit) excluded |
| `quantitative_question_without_figure` | "what percentage / how much / what value" answered without a figure ("a certain percentage", "no specific value") |
| `instruction_not_a_question` | title-like instructions ("State Bank of India FY2023") |
| `instruction_refers_to_excerpt` (extended) | now also "this part / this section of …" (not self-contained; also the source of the template duplicates) |

Duplicate instructions were already removed (exact + near-duplicate); 1 remained after the stricter checks.

**How the checks were developed (disclosure).** The new checks were written and refined while inspecting round-1
outputs. Refinements fixed regex bugs (multi-word cues across line breaks, sentence splitting, years matched as
figures) and false positives *of the new checks* (bare figures without a metric name, definitions using "higher",
accounting terms); several refinements made checks stricter (comparative cue required in the same statement,
direction/co-location/quantitative checks, "this part"). The round-1 checks of Phase A were never relaxed. The check
set was frozen before the regeneration plan was built, and the same frozen checks will be applied to round 2.

### 8.3 Results

| | Items |
|---|---|
| passed all checks before repair | 104 |
| instructions repaired → passed all checks | 145 → 145 |
| passed after repair, before de-duplication | 249 |
| duplicates removed | 1 |
| **teacher examples accepted (`auto-checked`)** | **248** (minimum 300: **not met**) |
| derived abstention examples (auto-checked) | 30 |

Accepted by category: fact_extraction 132, terminology 45, unit_interpretation 36, comparison 27, summary 8.
Removal waterfall (each rejected item counted once at its first failing check: content checks first, then format,
then the repairable bank/FY) and the non-exclusive table: `results/dataset/round1_report.md`. Largest removers:
instruction refers to the excerpt / "this part" 73, response too short 73, number not grounded (value + unit) 69,
unparseable 44, unsupported comparative 39, comparison without two figures 33, quantitative question without
figure 30.

Because fewer than 300 passed, **no splits and no training zip were built**. The 412 failed items are regenerated
with prompt `gen-v2` (section 4 rules plus: bank and FY required in every question, complete-sentence answers naming
the metric, flat JSON, no "this part", comparisons only when stated with a consistent direction, no targets as
actuals, no "not provided" answers; no copyable concrete examples in the prompt). Plan:
`data/generation/regeneration_plan_v2.jsonl` (each item keeps its id/excerpt/category and lists its previous
failures); bundle `colab_inputs/regeneration_inputs.zip`; run: COLAB_RUN_INSTRUCTIONS.md Part 1b.

### 8.4 Known limitations of the accepted items (not detectable by the checks)

* Teacher definitions in terminology answers can be wrong (e.g. one accepted answer defines "credit cost" as an
  interest rate) — knowledge-distillation risk; definitions are not verified.
* Filler such as "and the basis was standalone" for a non-financial-statement item, or a regulatory minimum given as
  the bank's value, passes the checks.
* Topic overlap without answer leakage: an Axis FY2026 item mentions the completed Citibank consumer-business
  acquisition (benchmark Q07 asks for its date; the date is not in the item, so the leakage rules do not fire).

## 9. Phase C, round 2 — final dataset (measured 2026-11-25)

Input: `regeneration_outputs_20261124_211839.zip` — 412/412 items regenerated with prompt `gen-v2` on a Colab T4 in
1,597 s (2 sessions; plan SHA-256 identical to `data/generation/regeneration_plan_v2.jsonl`); 2 unparseable,
0 truncated. Merged with round 1 by `scripts/build_dataset.py --generation-zip <round1> <round2>` (the round-2
attempt replaces round 1 for the 412 ids). **The checks were the frozen round-1 checks** (`git diff e406bcd -- src/
scripts/build_dataset.py configs/` empty), run on every item.

| | Items |
|---|---|
| round 1 (`gen-v1`) kept | 248 accepted (incl. 144 with repaired instructions) |
| round 2 (`gen-v2`) | 172 of 412 accepted |
| duplicates removed | 1 |
| **teacher examples accepted (`auto-checked`)** | **420** (minimum 300: met) |
| derived abstention examples | 50 (all auto-checked) |
| **final dataset** | **470** (cap 500 not reached) |
| splits (document-level) | train 383 (16 reports), validation 42 (`hdfc_fy2023`, `icici_fy2024`), test 45 (`axis_fy2025`, `kotak_fy2024`) — superseded: 379 / 43 / 46 after §9.1 |
| cross-split overlap | clean (no shared reports, chunks or questions; no near-duplicates) |

Final categories: fact_extraction 181, summary 89, unit_interpretation 62, terminology 57, abstention 50,
comparison 31. Round 2 fixed summaries (81/102 accepted) but not comparisons (4/113): the teacher often answered a
comparison item with a single figure, or wrote a title instead of a question.

Removal waterfall over the merged 660 (first failing check; full tables in `results/dataset/dataset_report.md`):
comparison without two figures 76, number not grounded (value + unit) 45, instruction not a question 41,
unsupported comparative 24, response too short 19, summary bullets 14, target as actual 9, comparison that compares
nothing 5, unparseable 2, figures not from one statement 2, duplicate 1, unsupported direction 1, term missing 1.
Leakage: 0 (re-checked on every final record).

Tokenised with the Qwen2.5 chat template: 0 conversations over `max_seq_length` (max 1,080 tokens, p50 856); 25,289
supervised (answer) tokens in train.

### 9.1 Records excluded by owner decision (2026-11-25)

Two records passed every automatic check but are misleading. The project owner decided to exclude them; they are
listed in `configs/exclusions.yaml` and `scripts/build_dataset.py` marks them `failed-check` with failure code
`excluded:owner_decision` and an `exclusion_reason` field:

| id (both were in train) | Exclusion reason |
|---|---|
| `icici_fy2023_mpnet_c500_00058__fact_extraction` | the source chunk ends mid-figure ("… i.e. ₹ 10."); the answer "₹ 10" omits the scale unit that was cut off and is misleading |
| `kotak_fy2026_mpnet_c500_00076__fact_extraction` | the answer "₹74,146.59" drops the unit "crore" although the question asks for crore; it passes the currency-only rule of the number check but is misleading |

The checks themselves were not changed. Effect (all frozen checks re-run): 418 teacher examples + 50 derived
abstention examples = **468**; **train 379 / validation 43 / test 46**. Besides the 2 removed train records, the
seeded abstention selection (which draws from the accepted records) re-shuffled, moving abstention examples from
43/3/4 to 41/4/5 across train/validation/test; 7 final records (all in train) now carry `normalised_fields`
(the 6 normalised teacher records + 1 abstention excerpt). Section 8.4's limitations (teacher definitions, filler phrases, topic
overlap with Q07) still apply.

## 10. Rupee-glyph normalisation "H" → "₹" (disclosed data fix, 2026-11-25)

**Problem.** Some report PDFs render the rupee sign with a glyph that text extraction turns into the letter "H"
("H 3,283.11 crore"); the teacher copied it into answers. **Fix** (`src/finllm/glyphs.py`, rule `rupee-glyph-H-v1`,
applied by `scripts/build_dataset.py` before validation): every "H" directly before a number is classified, and only
clear cases are changed to "₹" — in the instruction, the response **and** the source excerpt used for grounding (the
grounding excerpts in `chunk_texts`, each record's `context` and the abstention pool are normalised by the same
deterministic function, so the grounding check still compares like with like).

| Class | Pattern | Action |
|---|---|---|
| ₹ (unit) | "H" + number + crore / lakh / billion / million / thousand / trillion (also ranges "H10- 50 Lakh") | → "₹" |
| ₹ (marker) | "H" + number + "/-", "each", "per (equity) share", "paid up"; or "face value (of)" / "dividend of" directly before "H" | → "₹" |
| ₹ (same bank) | "H" + a formatted amount (digit grouping or decimals: "H 10,000", "H 2.50") in an excerpt of a bank whose excerpts contain at least one "H <number> <unit>" case — SBI, Kotak, Axis, HDFC (not ICICI) | → "₹" |
| not ₹ | half-years "H1 FY25", "H2 2025", "H2-2025", "H1FY23"; "H2H" (host-to-host) | unchanged |
| ambiguous | anything else (e.g. "H800–H900" without unit) | item **excluded** (never guessed); such excerpts are not used as abstention contexts |

Every change is recorded on the record: `normalised_fields` (e.g. `["context", "response"]`) and `normalisation`
(rule, replacement, per-field count and example snippets). Responses are otherwise unchanged; numbers and units are
not touched. Two rules were added after inspecting the first run of the normaliser: "H2-2025" is a half-year (it
had been classified ambiguous) and "face value H 5" is ₹ (its item had been excluded). Tests: `tests/test_glyphs.py`.

**Result (frozen checks re-run on all 660 items + abstention):** 6 generated candidates normalised (all 6 accepted;
5 only in the excerpt, plus the two Kotak records whose answers read "₹ 3,283.11 crore" and "₹ 10,000"),
1 candidate excluded as ambiguous (`hdfc_fy2025_mpnet_c500_00250__comparison`, "H800–H900"; it also failed
`comparison_without_two_figures`, so no previously accepted item was lost), 3 abstention examples with a normalised
excerpt, 12 eligible excerpts with an ambiguous "H" no longer used as abstention contexts (this changed the seeded
choice of 9 abstention excerpts in train). Counts after this step: 420 teacher + 50 abstention = 470 (train 383 / validation 42 / test 45; superseded by the
exclusions of §9.1: 468 = 379 / 43 / 46); no final instruction or answer contains "H" + number. The frozen check code (`numbers.py`, `quality.py`, `validation.py`, `leakage.py`, `repair.py`,
`configs/`) is unchanged.
