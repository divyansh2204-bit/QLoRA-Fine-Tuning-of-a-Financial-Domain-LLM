# Project explanation

## The question

Can a small open-weight model (Qwen2.5-1.5B-Instruct), fine-tuned cheaply with QLoRA on a few hundred
instruction-response pairs derived from Indian bank annual reports, answer financial questions better than the same
model without fine-tuning — and how does it compare with a retrieval-augmented (RAG) system over the same reports?

## Why this is harder than it looks

* **Units and bases.** Indian banks report in ₹ crore (10⁷), ICICI Bank mostly in ₹ billion (10⁹), schedules in
  ₹ thousands ("000s omitted"), and both standalone and consolidated figures. "₹ 501.47 billion" and
  "₹ 50,147 crore" are the same amount, but a model that writes "₹ 501.47 crore" is off by a factor of 100.
* **Indian digit grouping** (27,14,715 = 2,714,715) and financial-year labels (FY2025-26 = April 2025–March 2026;
  "FY2026" in the RAG corpus).
* **Facts change every year.** FY2025–FY2026 figures are after the base model's pre-training data, so it cannot know
  them; a few hundred training examples that by design exclude the benchmark answers cannot teach them either.

## What fine-tuning can plausibly change

1. **Format**: concise answers, figure + unit + period + basis, a source line.
2. **Reading behaviour**: copying the figure from the excerpt with its unit instead of paraphrasing or converting.
3. **Abstention**: saying the excerpt does not contain the answer (taught by derived abstention examples).
4. **Terminology**: CASA, NIM, GNPA, PCR, CRAR, LCR used correctly.

What it should not be expected to do: recall new facts closed-book. RAG supplies facts at question time; the two
approaches are complementary.

## How the data is built honestly

* Every example comes from one real excerpt (bank, FY, PDF pages). A 7B teacher writes the question and answer
  (disclosed as knowledge distillation); every number in the answer must be printed in the excerpt with the same
  unit, otherwise the example is dropped. Status is `auto-checked` at best — nothing is human-reviewed.
* Benchmark evidence is removed *before* generation (pages, near-duplicates, quotes, answer figures of the same
  bank), and train/validation/test are separated by report.
* The demonstration dataset used by tests is synthetic ("Demo Bank", FY2099) and labelled as such.

## How it is evaluated

Base vs fine-tuned (identical prompts, greedy decoding, both 4-bit) on (1) the 20-question RAG benchmark closed-book,
(2) the same questions with the exact sources RAG's generator saw, (3) unseen-report test examples; RAG's saved
answers are scored with the same deterministic metrics (factual/numerical correctness, units, unsupported numbers,
abstention, format, latency). Model size (1.5B vs RAG's 7B) is a confounder and is reported as such.

## Status

Complete (2026-11-25). Dataset: 468 examples (two teacher rounds, automatic checks, disclosed repairs). Measured
outcome: fine-tuning changed **format and abstention** (correct refusals 0/3 → 3/3; answers with invented numbers
17/20 → 5/20 closed-book) but **not factual accuracy** (0/17 closed-book before and after; 9/17 with RAG's sources
before and after). RAG with a 7B generator answers 14/17 — ahead, but confounded by model size.
Details: IMPLEMENTATION_REPORT.md §9.
