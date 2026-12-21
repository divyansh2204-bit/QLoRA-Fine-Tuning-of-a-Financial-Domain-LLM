# Implementation report

Last updated: 2026-11-25, **end of Phase D**. Every result below was measured: dataset generation (2 rounds) and
QLoRA training + evaluation ran on a Colab T4 (executed by the project owner); validation, scoring, the RAG comparison
and the error analysis ran locally. The RAG system's answers are the RAG project's saved outputs (not re-generated).

## 1. What was built

| Component | Where | Status |
|---|---|---|
| Hardware inspection | TRAINING_GUIDE.md §1 | done: Apple Silicon arm64, 16 GB RAM, MPS, no CUDA |
| Model selection + licence check | TRAINING_GUIDE.md §2 | done: Qwen2.5-1.5B-Instruct (student) and Qwen2.5-7B-Instruct (teacher), both Apache-2.0, not gated, revisions pinned |
| Read-only import from the RAG project | `scripts/import_rag_sources.py` | done, measured (below) |
| Leakage exclusion before generation | `src/finllm/leakage.py` | done, measured, tested |
| Generation plan (5 categories, 660 candidates) | `scripts/build_generation_plan.py` | done, measured |
| Teacher prompts + task categories | `src/finllm/prompts.py`, DATASET_DESIGN.md | done |
| Notebook 01 (generation) + bundle | `notebooks/01_…`, `colab_inputs/generation_inputs.zip` | run on Colab T4 (2 rounds) |
| Validation, dedup, abstention, splits, overlap | `validation.py`, `splitting.py`, `scripts/build_dataset.py` | done; dry-run on the real plan with a mock teacher |
| Tokenisation + loss masking | `src/finllm/tokenization.py` | done, tested with the real Qwen2.5 tokenizer |
| QLoRA config + training script | `configs/qlora_t4.yaml`, `scripts/train.py`, `training.py` | done; CPU smoke run with a tiny random model |
| Notebook 02 (baseline → train → fine-tuned eval → plots → zip) | `notebooks/02_…` | run on Colab T4 (24 Nov 2026, 22:55 UTC / 25 Nov IST, 1 session, no resume needed) |
| Inference + common evaluation interface + CLI comparison | `inference.py`, `evaluation/` | done; smoke-tested on CPU |
| Saved-RAG adapter | `SavedRAGSystem` | done; re-scored saved RAG outputs |
| Tests | `tests/` | 179 tests |
| Docs | `docs/` | complete, with measured results |

## 2. Measured in Phase A

**Source import** (16,128 chunks of the RAG project's `mpnet_c500` export, 0 schema errors):

| | Chunks |
|---|---|
| excluded for leakage (unique) | 1,000 — gold page 113, near-duplicate 88, gold quote 44, answer figure 462, answer string 490 (overlapping) |
| excluded for quality | 6,756 — bad extraction flags 128, cover letters 22, no eligible task 6,606 |
| **eligible** | **8,372** (all 20 reports, 228–505 per report) |

Gold pages exported: 37 (all gold evidence pages of the 17 answerable benchmark questions).
Generation plan: 660 items — fact_extraction 220, comparison 140, unit_interpretation 80 (table chunks),
summary 110, terminology 110; 32–34 per report; no shortfall. Teacher prompt length with the Qwen tokenizer:
mean 1,043, p95 1,165, max 1,248 tokens. `generation_inputs.zip`: 0.63 MB, 27 files.

**RAG baseline re-scored with this project's metrics** (saved outputs of the RAG default configuration, not
re-generated): 14/17 factually correct, 3/3 correct abstentions, 2/17 over-abstentions, 1/20 answers with a number
not found in the sources/gold pages, mean latency 24.4 s (Ollama on the owner's Mac). This matches the RAG project's
own reported 14/17 and 3/3, which shows the two projects score identically.

**Local smoke runs** (meaningful only as "the code runs"):

* Tiny random Qwen2-architecture model (2 layers, hidden 32) + real tokenizer, LoRA r = 4 on q/v, 4 steps on the
  10 synthetic Demo Bank records, CPU: loss 11.95 → 11.92 (≈ ln 151,936 = 11.93, as expected for random weights);
  adapter saved and re-loaded with identical logits; resume from checkpoint tested.
* Evaluation CLI on 2 benchmark questions (closed-book and with RAG contexts, ~7,300 prompt tokens) with that tiny
  model; scoring of the outputs; loss plot.
* Real generation code path with `Qwen/Qwen2.5-0.5B-Instruct` (local smoke only, CPU) on 4 plan items: all 4 outputs
  parsed as JSON; the validator rejected all 4 (questions without bank name, a summary without bullets, and an
  invented "₹1,000 million" net profit caught by the number check). This is the intended behaviour of the checks; the
  0.5B model is not the teacher.

## 3. Problems found and fixed during Phase A

1. **Resume could lose a record.** If a crash left a half-written last JSONL line, the next append was glued onto it
   and that record was silently lost. `append_jsonl` now starts on a new line; test added.
2. **Re-running a finished training cell trained extra steps** in the `max_steps` configuration (library behaviour
   when resuming at the final checkpoint mid-epoch). Epoch-based runs (the T4 config) were not affected; `train()`
   now skips a completed run, and a genuine interrupted run resumes from its last checkpoint (tested).
3. **Table chunks were never eligible** for `unit_interpretation` because their numbers carry table-level units only;
   eligibility now also accepts table-level unit declarations. The plan was rebuilt.
4. **False leakage hit from the metadata source line** ("PDF p. 100" matched ICICI's key `100`); the leakage check on
   records now ignores the source line (the context and answer body are still checked).
5. transformers 5.x API differences handled: `apply_chat_template` returns a dict by default (`return_dict=False`
   used), `warmup_ratio` is now a float `warmup_steps`, `dtype` instead of `torch_dtype`; effective generation config
   verified (greedy, repetition penalty 1.0).

## 4. Verification status

| Item | Status |
|---|---|
| Benchmark gold answers | NEEDS HUMAN VERIFICATION (inherited from the RAG project) |
| Generated dataset | final: 420 teacher examples `auto-checked` + 50 derived abstention = 470 (train 383 / validation 42 / test 45); "H" → "₹" glyph normalisation (DATASET_DESIGN.md §10); 2 misleading records excluded by owner decision (§9.1) → **final 468 = train 379 / validation 43 / test 46** |
| Training | measured (Colab T4, 72 steps, 1,376 s, peak 6.59 GB) |
| Base / fine-tuned evaluation | measured (86 items each; scores reproduced locally from the saved answers) |
| RAG comparison | done on the same 20 questions (saved RAG outputs, same metrics) |
| Licences | checked on the model cards (Apache-2.0, not gated) on 2026-11-24 |
| 7B student | not attempted; not claimed |

## 5. Phase C, round 1 (measured 2026-11-25)

* Colab run (owner): Tesla T4, Python 3.13.16, torch 2.14.1+cu130, transformers 5.22.2, peft 0.21.3, bitsandbytes
  0.50.2 (the pinned versions installed cleanly); 660/660 items in 2,139 s; plan SHA-256 matches the local plan.
  The Colab preliminary check reported 166/660 passing (Phase A checks, no leakage/duplicate checks).
* Locally: Phase A checks reproduce **166/660** exactly. With the disclosed instruction repair (145 repaired; responses
  unchanged) and the new quality checks, **248 teacher examples pass** (+ 30 derived abstention examples) — below the
  300 minimum. Checks were not loosened; no splits and no training zip were built.
* New in Phase C: `src/finllm/repair.py`, `src/finllm/quality.py` (10 checks), stricter `instruction_refers_to_excerpt`,
  removal waterfall and per-check tables in `scripts/build_dataset.py`, `scripts/build_regeneration_plan.py`,
  prompt `gen-v2`, regeneration mode of notebook 01, `colab_inputs/regeneration_inputs.zip` (412 items),
  COLAB_RUN_INSTRUCTIONS.md Part 1b. Details and the check-development disclosure: DATASET_DESIGN.md §8.
* Problems found while building the checks (fixed, with tests): multi-word cues not matching across line breaks;
  the source sentence splitter not splitting after "%." or before digits; "State …" treated as an imperative verb
  ("State Bank of India FY2023" accepted as an instruction); the year in "FY2099" matched as a compared figure;
  "~15%" not parsed; dates counted as compared figures. The local smoke run of prompt `gen-v2` with
  Qwen2.5-0.5B-Instruct showed that weak models copy concrete examples from the prompt verbatim, so the v2 prompt uses
  placeholders only.

## 6. Phase C, round 2 (measured 2026-11-25)

* Regeneration run (owner): Tesla T4, same pinned versions; 412/412 items in 1,597 s; 2 unparseable.
* Frozen checks (no change since commit e406bcd) on the merged 660: **420 teacher examples pass** (248 round 1 +
  172 round 2), 50 abstention examples derived → **470 final**; document-level splits 383 / 42 / 45, overlap clean,
  leakage 0. Details: DATASET_DESIGN.md §9, `results/dataset/dataset_report.md`.
* Verified locally before packaging: all splits tokenise (max 1,080 tokens, none dropped); CPU smoke training on the
  real train/validation files; the full notebook-02 command sequence (baseline eval → train → plot → fine-tuned eval
  → score) run inside the unpacked `training_inputs.zip` with the tiny CPU model.
* `colab_inputs/training_inputs.zip` (0.73 MB) built; COLAB_RUN_INSTRUCTIONS.md Part 2 written.

## 7. Rupee-glyph normalisation (2026-11-25)

"H" → "₹" for clear rupee-glyph artefacts in instruction, response and grounding excerpt (`src/finllm/glyphs.py`),
recorded per record (`normalised_fields`); ambiguous cases exclude the item. 6 generated candidates normalised (all
accepted), 1 excluded (already failing another check), 3 abstention excerpts normalised; counts unchanged (470;
383 / 42 / 45). Two classification bugs found on the first run and fixed (hyphenated half-year "H2-2025"; "face value
H 5"). `training_inputs.zip` rebuilt. 178 tests passed at this phase (now 179). Details: DATASET_DESIGN.md §10.

## 8. Owner exclusions (2026-11-25)

Two misleading records that passed all checks (truncated "₹ 10"; "₹74,146.59" without "crore") excluded via
`configs/exclusions.yaml` (failure code `excluded:owner_decision`). Frozen checks re-run: 418 teacher + 50 abstention
= **468; train 379 / validation 43 / test 46** (abstention selection re-shuffled). `training_inputs.zip` rebuilt.
178 tests passed at this phase (now 179).

## 9. Results (measured, Phase D)

Run: `results/colab/training/training_outputs_20261124_225500.zip` (Tesla T4 15 GB, Python 3.13.16, torch
2.14.1+cu130, transformers 5.22.2, peft 0.21.3, bitsandbytes 0.50.2). **Input verified:** the manifest shows
train 379 / validation 43 / test 46 and its SHA-256 hashes of the three splits, both configs, the benchmark and the
RAG contexts equal the local files; 379/379 and 43/43 conversations tokenised, none dropped (max 1,080 tokens).
Artefacts kept in git: `results/training/*.json`, `results/evaluation/*`, `results/plots/*.png`.

### 9.1 Training

| | Measured |
|---|---|
| model | Qwen/Qwen2.5-1.5B-Instruct, 4-bit NF4 + double quant, fp16 compute |
| trainable parameters | 18,464,768 LoRA parameters (r 16, all 7 linear layers × 28 blocks) — 1.2 % of the 1.54 B logical parameters (2.0 % of the 907 M parameter *tensors as stored*, where 4-bit weights are packed) |
| steps / epochs | 72 optimizer steps, 3 epochs, effective batch 16 |
| training time | **1,376 s (23 min)**; 0.83 samples/s |
| peak GPU memory (training) | **6.59 GB** (`torch.cuda.max_memory_allocated`; T4 has 15 GB) |
| training loss | 0.713 (step 1) → 0.26 (step 8) → ~0.12 (epoch 2) → ~0.05–0.09 (epoch 3); mean 0.163 |
| validation loss | 0.188 (step 10) → 0.162 (20) → **0.1476 (step 30, best)** → 0.148–0.150 (steps 40–72) |
| kept adapter | checkpoint-30 (lowest validation loss; `load_best_model_at_end`) |

![loss curve](../results/plots/loss_curve.png)

Interpretation: the answer format and phrasing are learned within ~1 epoch. After step 30 the training loss keeps
falling (to ~0.05–0.09) while the validation loss on the two held-out reports stays flat/slightly up (0.148 → 0.150):
mild over-fitting to the training reports' wording. The best-checkpoint rule kept the step-30 adapter. The very low
absolute losses mean the student imitates the teacher's style closely; they say nothing about factual accuracy.

### 9.2 Benchmark: base vs fine-tuned vs RAG (20 questions: 17 answerable, 3 unanswerable)

Same questions for all systems; deterministic metrics; greedy decoding; base and fine-tuned share prompts and 4-bit
quantisation. "+ RAG's sources" = the exact sources the RAG generator saw (Q19, SBI FY2027, has
none: that report is not in the corpus, so the RAG system abstained before retrieval; Q18 had 5 chunks and the RAG
model abstained after seeing them).

| System | Factually correct (of 17) | Number match | Abstained on answerable | Correct abstention (of 3) | Answers with unsupported numbers (of 20) | Mean output tokens | Mean latency |
|---|---|---|---|---|---|---|---|
| Base 1.5B, closed-book | 0 | 0/15 | 0 | 0 | 17 | 30 | 0.69 s |
| **Fine-tuned 1.5B, closed-book** | 0 | 0/15 | 8 | **3** | **5** | 39 | 1.45 s |
| Base 1.5B + RAG's sources | 9 | 7/15 | 0 | 0 | 4 | 29 | 3.46 s |
| **Fine-tuned 1.5B + RAG's sources** | 9 | 7/15 | 1 | **3** | **2** | 58 | 5.65 s |
| RAG (qwen2.5:7b, own retrieval) | **14** | 12/15 | 2 | 3 | 1 | — | 24.4 s* |

\* RAG latency was measured by the RAG project on the owner's Mac with Ollama (retrieval + generation) and is **not
comparable** to the T4 numbers. T4 latency = wall time of a batch of 4 ÷ 4.

![benchmark comparison](../results/plots/benchmark_comparison.png)

**Model-size confounder.** The RAG system's generator is `qwen2.5:7b`; the student is 1.5B. With identical sources
the 7B generator answers 14/17 and the fine-tuned 1.5B 9/17: that gap mixes model size (≈5×), a different prompt
(numbered sources with citations) and fine-tuning. These numbers do **not** show that fine-tuning beats RAG — they show
the opposite on factual accuracy — and they do not isolate "fine-tuning vs retrieval" either. With 17 answerable
questions one question is 5.9 points; differences of 1–2 questions are noise.

### 9.3 Internal test (46 generated items from the 2 unseen test reports, answered with their excerpt)

| Metric | Base | Fine-tuned |
|---|---|---|
| ROUGE-L F1 vs teacher reference | 0.386 | **0.712** |
| reference numbers reproduced | 0.758 | **0.828** |
| every number in the excerpt with the same unit | 0.976 | 0.976 |
| exact canonical "Source:" line | 0.000 | **0.976** |
| abstains exactly when it should (5 abstention items + 41 answerable) | 0.913 | **0.957** (abstention items 2/5 → 5/5) |
| mean output tokens / latency | 53 / 1.70 s | 75 / 3.37 s |

![internal test](../results/plots/internal_test.png)

The references are teacher outputs, so ROUGE-L measures closeness to the teacher's style (distillation), not truth.

### 9.4 Error analysis (full table: `results/evaluation/error_analysis.md`)

* **Closed-book, base:** answers every question, including the 3 unanswerable ones, with invented figures
  (17/20 answers contain unsupported numbers; placeholder-like values such as "₹ 1,234,567 crore").
* **Closed-book, fine-tuned:** abstains on 8 answerable and all 3 unanswerable questions; still answers 9 answerable
  questions wrongly. **New failure mode introduced by fine-tuning:** all 9 of those answers end with an invented
  "Source: …" line (it learned the citation *format*; with no excerpt it cites nothing real), and its abstention
  template says "the provided excerpt" even when no excerpt was given (11 answers). Unsupported numbers 17 → 5.
* **With RAG's sources:** base and fine-tuned both 9/17, but not the same 9: fine-tuning fixed Q14 (states both PAT
  figures) and broke Q01 (picked ₹70,901 crore instead of ₹80,032 crore). Remaining errors of both: wrong figure for a
  second quantity (Q09 growth rate), metric confusion (Q10: the fine-tuned model answered NIM with net-interest-income
  amounts), unsupported cross-bank conclusion when the sources only cover one bank (Q12), unit/scale errors with
  ₹ billion and ₹ '000 (Q15, Q16), standalone-vs-consolidated confusion (Q17). Q03's CASA ratio is not in the retrieved
  sources: the fine-tuned model (and RAG) abstain, the base invents 1.76 %. All 16 fine-tuned source lines in this mode
  cite pages of a provided excerpt.
* **RAG 7B:** 14/17; errors are retrieval misses (Q03, Q12 → correct abstentions on missing evidence) and basis
  confusion (Q17). Two answers are scored correct by the number rule although part of the answer is wrong (Q15 unit
  conversion; Q16 says "crore" for a ₹ '000 balance sheet) and Q14 says "No … increased" although reported PAT fell —
  a limitation of the deterministic metric that applies to all systems.

### 9.5 What improved: formatting, terminology or factual accuracy?

* **Formatting — yes, clearly.** Canonical source line 0 % → 98 % on unseen reports; complete-sentence answers
  naming the metric, unit and period (output roughly doubles in length); closer to the teacher's style (ROUGE-L
  0.39 → 0.71).
* **Abstention / unsupported numbers — yes, the most useful change.** Unanswerable questions 0/3 → 3/3 in both modes;
  answers with unsupported numbers 17 → 5 (closed-book) and 4 → 2 (with sources); abstention items on unseen reports
  2/5 → 5/5. Cost: 8/17 answerable questions refused closed-book (the base answered them all — wrongly).
* **Domain terminology — not measurable here.** The benchmark has no terminology questions and the internal test
  has only 3 terminology items (ROUGE-L 0.67 → 0.79); no claim is made.
* **Factual accuracy — no improvement.** Closed-book 0/17 → 0/17 (expected: the training data excludes every
  benchmark answer and most facts are after the base model's training data); with identical sources 9/17 → 9/17.
  Reference-number recall on unseen reports rose modestly (0.76 → 0.83), but numbers grounded in the excerpt stayed
  at 0.98.
* **Versus RAG:** RAG (7B, own retrieval) is ahead on factual accuracy, 14/17 vs 9/17 for the fine-tuned 1.5B with the
  same sources, confounded by model size. Fine-tuning made the small model *safer* (fewer invented numbers, correct
  refusals) but not more *accurate*. The natural next step is the combination: a fine-tuned reader inside the RAG
  pipeline — a size-matched comparison (7B student) would be needed to separate the effects.

### 9.6 Limitations

17 answerable questions (gold answers NEEDS HUMAN VERIFICATION); one training run, one seed, greedy decoding (no
variance estimate); teacher-generated training data (knowledge distillation; references of the internal test are also
teacher outputs); deterministic number-based scoring misses wrong conclusions with right numbers; latency not
comparable across hardware; the fine-tuned model's adapter is not merged (adds latency).
