# Implementation report

Last updated: 2026-11-25, **end of Phase C** (dataset final, training zip built). Everything marked *measured* was
actually run. Dataset generation (2 rounds) ran on Colab (owner). **QLoRA training, loss curves, base/fine-tuned
evaluation, the model comparison and the error analysis are PENDING — not yet run.**

## 1. What was built

| Component | Where | Status |
|---|---|---|
| Hardware inspection | TRAINING_GUIDE.md §1 | done: Apple Silicon arm64, 16 GB RAM, MPS, no CUDA |
| Model selection + licence check | TRAINING_GUIDE.md §2 | done: Qwen2.5-1.5B-Instruct (student) and Qwen2.5-7B-Instruct (teacher), both Apache-2.0, not gated, revisions pinned |
| Read-only import from the RAG project | `scripts/import_rag_sources.py` | done, measured (below) |
| Leakage exclusion before generation | `src/finllm/leakage.py` | done, measured, tested |
| Generation plan (5 categories, 660 candidates) | `scripts/build_generation_plan.py` | done, measured |
| Teacher prompts + task categories | `src/finllm/prompts.py`, DATASET_DESIGN.md | done |
| Notebook 01 (generation) + bundle | `notebooks/01_…`, `colab_inputs/generation_inputs.zip` | built; **not yet run** |
| Validation, dedup, abstention, splits, overlap | `validation.py`, `splitting.py`, `scripts/build_dataset.py` | done; dry-run on the real plan with a mock teacher |
| Tokenisation + loss masking | `src/finllm/tokenization.py` | done, tested with the real Qwen2.5 tokenizer |
| QLoRA config + training script | `configs/qlora_t4.yaml`, `scripts/train.py`, `training.py` | done; CPU smoke run with a tiny random model |
| Notebook 02 (baseline → train → fine-tuned eval → plots → zip) | `notebooks/02_…` | built; input zip is created in Phase C; **not yet run** |
| Inference + common evaluation interface + CLI comparison | `inference.py`, `evaluation/` | done; smoke-tested on CPU |
| Saved-RAG adapter | `SavedRAGSystem` | done; re-scored saved RAG outputs |
| Tests | `tests/` | 158 passing |
| Docs | `docs/` | drafted; results sections PENDING |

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
| Training | PENDING — not yet run |
| Base / fine-tuned evaluation | PENDING — not yet run |
| RAG comparison | RAG side available (saved outputs); comparison PENDING |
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
H 5"). `training_inputs.zip` rebuilt. 178 tests pass. Details: DATASET_DESIGN.md §10.

## 8. Owner exclusions (2026-11-25)

Two misleading records that passed all checks (truncated "₹ 10"; "₹74,146.59" without "crore") excluded via
`configs/exclusions.yaml` (failure code `excluded:owner_decision`). Frozen checks re-run: 418 teacher + 50 abstention
= **468; train 379 / validation 43 / test 46** (abstention selection re-shuffled). `training_inputs.zip` rebuilt.
178 tests pass.

## 9. Results

**PENDING — not yet run.** To be filled in Phase D with the real numbers from `results/colab/training/`:
training/validation loss curves, model comparison table (base / fine-tuned × closed-book / same-context; RAG),
internal test metrics, error analysis, example response comparisons, and an assessment of whether changes are in
formatting, terminology or factual accuracy.
