# Evaluation methodology

Status: complete. Results were measured in the Colab T4 run that ended 24 Nov 2026, 22:55 UTC / 25 Nov IST, then scored locally; they are in
`docs/IMPLEMENTATION_REPORT.md` §9, `results/evaluation/` and `results/plots/`. The RAG system's answers are the RAG
project's saved outputs, re-scored with the same code (not re-generated).

## 1. Systems compared

| System | Model | Gets the facts from | How it is run |
|---|---|---|---|
| Base | Qwen2.5-1.5B-Instruct, 4-bit NF4 | its pretrained weights (closed-book) or the provided excerpts | notebook 02, `evaluation/evaluate.py --system base` |
| Fine-tuned | same 4-bit base + QLoRA adapter | same | notebook 02, `--system finetuned` |
| RAG | `qwen2.5:7b` (Ollama, temperature 0), MPNet 1,000-token chunks, dense top-5, metadata filter | its own retrieval | saved outputs of the RAG project (`results/answers/mpnet_1000_5_on_dense.jsonl`), not re-generated |

All systems implement one interface (`finllm.evaluation.systems.AnswerSystem.answer_batch(items) → SystemAnswer`).
If the saved RAG outputs were missing, `LiveRAGSystem` would call the RAG project's `answer()` with **that
project's own venv** in a subprocess; if that is also impossible, `PendingSystem` returns status "pending" and the
table says PENDING — RAG outputs are never invented.

## 2. Evaluation sets

1. **Benchmark, closed-book** — the RAG project's 20 questions (17 answerable, 3 unanswerable), question only.
   Gold answers are marked **NEEDS HUMAN VERIFICATION** in the RAG project and remain so here.
2. **Benchmark, same context as RAG** — the same 20 questions, each with the exact sources the RAG generator saw
   (4–5 chunks of ~1,000 tokens; Q19, SBI FY2027, has none because that report is not in the corpus and the RAG system
   abstained before retrieval; Q18 had 5 chunks and the RAG model abstained after seeing them). This isolates
   the *generator*: base 1.5B vs fine-tuned 1.5B vs RAG's 7B, given identical evidence.
3. **Internal test split** — generated, auto-checked examples from two held-out reports (`axis_fy2025`,
   `kotak_fy2024`), answered with their excerpt. Measures the trained behaviour on unseen documents. Its
   references are teacher outputs (distillation), so a high score means "matches the teacher", not "correct".

Leakage: every chunk on a gold page, every near-duplicate of a gold page, every chunk with a gold quote, and every
same-bank chunk containing an answer figure or answer date was excluded **before** generation (DATASET_DESIGN.md §2),
and the check is repeated on the final records. The benchmark is never used for training or model selection
(model selection uses validation loss only).

## 3. Decoding and fairness

* Greedy decoding (`do_sample=False`), `repetition_penalty=1.0` (not Qwen's default 1.1), `max_new_tokens=320`,
  a fresh `GenerationConfig` so that checkpoint sampling defaults are not applied (verified: effective
  repetition penalty 1.0, greedy).
* Byte-identical prompts for base and fine-tuned: the same `build_student_messages` builds training prompts and
  evaluation prompts (tested: `test_training_and_inference_prompts_are_identical`).
* Same 4-bit quantisation for base and fine-tuned, so the difference is the adapter alone.
* The student's system prompt asks it to use only the excerpts, keep units, and say when it does not know. The base
  model gets this instruction too, so the fine-tuned model is not compared with an un-instructed base model.

## 4. Metrics (all deterministic; `src/finllm/evaluation/metrics.py`)

| Metric | Definition |
|---|---|
| factual correct | answerable question, not abstained, every required-number group matched (digits compared, Indian/Western grouping equal) and every required string (dates) present — the same rule the RAG project uses |
| numerical correct | `number_match` alone (all required figures present) |
| unit match | one of the required units appears (crore / billion / % …) |
| unsupported numbers | answer numbers (not years/FY labels) found in none of: the provided excerpts, the question's gold evidence pages, the question, the reference answer — likely hallucinated or computed |
| numbers grounded in context | (context modes) every number appears in the provided excerpts with the same unit |
| abstention | the answer leads with a refusal ("does not contain", "cannot answer", "INSUFFICIENT_EVIDENCE" …, first 220 chars); **correct abstention** on the 3 unanswerable questions; **over-abstention** on the 17 answerable ones |
| format OK | not truncated, no chat/JSON artefacts, ≤ 1,200 characters, no large rupee amount without a scale unit |
| internal: numbers grounded, reference-number recall, ROUGE-L F1, source-line exact, abstention OK | see `metrics.py` docstring |
| latency | per-answer wall time. Batched generation (batch 4) reports batch time ÷ batch size; RAG latency was measured on the owner's Mac with Ollama and is **not comparable** to T4 latency |

Consistency check: re-scoring the saved RAG outputs with this code reproduces the RAG project's own published
result for that configuration (14/17 factually correct, 3/3 correct abstentions; `tests/test_metrics.py`).

No LLM judge is used. With 17 answerable questions one question is 5.9 percentage points; differences of one or
two questions are noise, and the report will say so.

## 5. What the comparison can and cannot show

* **Closed-book factual accuracy is not expected to improve.** The training excerpts exclude every benchmark answer,
  most benchmark facts are from FY2025–FY2026 (after the base model's pre-training data), and a few hundred
  examples cannot store new facts reliably. Expected changes: answer *format* (concise, units, source line),
  *terminology*, and *abstention* behaviour. If closed-book scores rise, the error analysis must check whether the
  answers are actually guesses that happen to match.
* **Same-context comparison** shows whether fine-tuning makes the 1.5B model a better *reader* of excerpts
  (extracts the right figure with its unit, does not invent numbers).
* **Model size confounds the RAG comparison:** RAG uses a 7B generator, the student is 1.5B. A RAG win does not
  show that RAG is better than fine-tuning, and vice versa; the two are complementary (fine-tuned reader inside a
  RAG pipeline is the natural combination).
* Fine-tuning is **not** claimed to outperform RAG.

## 6. Error analysis (Phase D)

For each system and question: wrong figure (which one — previous year? other basis? other unit?), unit error
(crore vs billion), standalone/consolidated confusion, hallucinated number, wrong abstention, format failure.
Example response comparisons (base vs fine-tuned vs RAG) for the most informative questions.

## 7. Measured results (summary; details in IMPLEMENTATION_REPORT.md §9)

| System | Factually correct (17) | Correct abstention (3) | Unsupported-number answers (20) |
|---|---|---|---|
| Base 1.5B closed-book | 0 | 0 | 17 |
| Fine-tuned 1.5B closed-book | 0 | 3 | 5 |
| Base 1.5B + RAG's sources | 9 | 0 | 4 |
| Fine-tuned 1.5B + RAG's sources | 9 | 3 | 2 |
| RAG qwen2.5:7b (own retrieval) | 14 | 3 | 1 |

As expected in §5: closed-book factual accuracy did not improve; the measurable gains are format and abstention /
fewer invented numbers. The same-context comparison shows the fine-tuned 1.5B reader at 9/17 vs RAG's 7B generator at
14/17 — confounded by model size. Metric limitation observed: the number-based rule scored three RAG answers correct
whose conclusion or unit statement is partly wrong (Q14, Q15, Q16; see `results/evaluation/error_analysis.md`).
