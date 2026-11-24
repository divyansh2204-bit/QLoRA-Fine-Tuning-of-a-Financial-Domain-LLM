# QLoRA Fine-Tuning of a Financial Domain LLM (Indian bank annual reports)

Fine-tune **Qwen2.5-1.5B-Instruct** (Apache-2.0) with **QLoRA** (4-bit NF4 base + LoRA adapters) on instruction data
grounded in the annual reports of five Indian banks (SBI, HDFC Bank, ICICI Bank, Axis Bank, Kotak Mahindra Bank;
FY2023–FY2026), and compare **base model vs fine-tuned model vs a RAG system** on the same 20-question benchmark.

> **Status — Phase C round 1 (2026-11-25).** Round-1 generation ran on Colab (660 items). After all checks
> (incl. a disclosed instruction repair and new quality checks) **248 examples pass — below the 300 minimum**, so the
> 412 failed items are being regenerated with an improved prompt (`colab_inputs/regeneration_inputs.zip`,
> COLAB_RUN_INSTRUCTIONS.md Part 1b). **Training and all model results are PENDING — not yet run.** Nothing in this
> repository claims a trained model.
> Progress log: [PROGRESS.md](PROGRESS.md).

## Results

| | Status |
|---|---|
| Generated dataset (target 300–500 auto-checked examples) | round 1: 248 of 660 pass (+30 derived abstention) — regeneration of 412 PENDING ([report](results/dataset/round1_report.md)) |
| Training / validation loss curves | PENDING — not yet run |
| Base vs fine-tuned (closed-book, same-context, unseen reports) | PENDING — not yet run |
| RAG (`qwen2.5:7b`, saved outputs re-scored with this project's metrics) | 14/17 factually correct, 3/3 correct abstentions — same as the RAG project reports |

## How it works

1. **Import (read-only)** chunk exports, gold pages, benchmark and saved answers from the separate RAG project
   (`~/Desktop/bank-annual-report-rag`). **Leakage exclusion before generation:** 1,000 of 16,128 chunks removed
   (gold pages, near-duplicates, gold quotes, same-bank chunks containing benchmark answer figures/dates);
   8,372 remain eligible.
2. **Plan** 660 candidates in 5 task categories (fact extraction, comparison, unit interpretation, summary,
   terminology), balanced over all 20 reports.
3. **Generate (Colab, notebook 01)** with teacher **Qwen2.5-7B-Instruct** (Apache-2.0, 4-bit) — disclosed as
   **knowledge distillation**.
4. **Validate** every example: fields, format, **unit-aware number grounding** (every number must be printed in the
   excerpt with the same unit; ₹ crore ≠ ₹ billion; rounding/conversion rejected), source reference, leakage,
   duplicates. Labels: `auto-checked` or `failed-check` — never "verified". Add derived abstention examples;
   **document-level** train/validation/test split.
5. **Train (Colab, notebook 02)**: baseline evaluation → QLoRA (r 16, α 32, all linear layers, lr 2e-4, 3 epochs,
   effective batch 16, paged 8-bit AdamW, fp16, gradient checkpointing) with explicit assistant-only loss masking →
   fine-tuned evaluation → loss plots → one output zip. Resumable after disconnects.
6. **Evaluate** with one interface for all systems and deterministic metrics: factual and numerical correctness,
   units, unsupported numbers, abstention, format, latency. RAG answers are the RAG project's saved outputs, never
   invented. RAG uses a 7B model vs the 1.5B student: **model size is a confounder**, and fine-tuning is not claimed
   to beat RAG.

## Repository layout

```
src/finllm/        library: numbers (unit-aware grounding), schema, prompts, leakage, source_import, generation,
                   validation, splitting, tokenization (loss masking), training, inference, evaluation/, plots, colab
scripts/           import_rag_sources, build_generation_plan, package_generation_inputs, generate_dataset (GPU),
                   build_dataset (Phase C), package_training_inputs, train, make_plots, make_demo_dataset, build_notebooks
evaluation/        evaluate (generate answers), score (metrics + comparison tables), compare (CLI side-by-side)
notebooks/         01_generate_dataset_colab.ipynb, 02_train_qlora_colab.ipynb
configs/           data.yaml, generation.yaml, qlora_t4.yaml, smoke_cpu.yaml, eval.yaml
data/benchmark/    questions.json (20-question benchmark from the RAG project; gold answers NEEDS HUMAN VERIFICATION)
data/demo/         demo_dataset.json — SYNTHETIC "Demo Bank" records for pipeline tests (fictional figures)
data/{source,rag,generation,dataset}/   generated / imported data (git-ignored)
colab_inputs/      zips to upload to Colab (git-ignored)
results/           results/colab/{generation,training}/ ← put the downloaded Colab zips here (git-ignored contents)
tests/             pytest suite (tiny random model, real tokenizer, mocked teacher; no GPU)
docs/              see below
```

## Quick start (Mac, CPU only)

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt && .venv/bin/pip install -e .
.venv/bin/python scripts/import_rag_sources.py        # needs the RAG project's exports (read-only)
.venv/bin/python scripts/build_generation_plan.py
.venv/bin/python scripts/package_generation_inputs.py  # -> colab_inputs/generation_inputs.zip
.venv/bin/python -m pytest -q                          # 158 tests
```

Colab steps, runtime and resume instructions: **[docs/COLAB_RUN_INSTRUCTIONS.md](docs/COLAB_RUN_INSTRUCTIONS.md)**.
Local smoke training/evaluation: [docs/TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md) §5.

## Documentation

* [ARCHITECTURE.md](docs/ARCHITECTURE.md) — data flow, modules, design decisions
* [PROJECT_EXPLANATION.md](docs/PROJECT_EXPLANATION.md) — the question, what fine-tuning can and cannot change
* [DATASET_DESIGN.md](docs/DATASET_DESIGN.md) — sources, import interface, leakage rules, categories, prompts, checks
* [QLORA_CONCEPTS.md](docs/QLORA_CONCEPTS.md) — transformers, loss, quantisation, LoRA, QLoRA, adapters, hyperparameters
* [TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md) — hardware, models and licences, every config value explained
* [EVALUATION_METHODOLOGY.md](docs/EVALUATION_METHODOLOGY.md) — systems, sets, metrics, confounders
* [INTERVIEW_PREPARATION.md](docs/INTERVIEW_PREPARATION.md) — 30 technical questions with answers
* [IMPLEMENTATION_REPORT.md](docs/IMPLEMENTATION_REPORT.md) — what was built, measured, fixed and what is pending
* [COLAB_RUN_INSTRUCTIONS.md](docs/COLAB_RUN_INSTRUCTIONS.md) — exact Colab steps (Part 1 ready; Part 2 in Phase C)
* [docs/spec.md](docs/spec.md) — the task specification

## Licences and data

Code: this repository. Models: Qwen2.5-1.5B-Instruct and Qwen2.5-7B-Instruct, Apache-2.0 (verified on the model cards,
not gated). Annual reports: owner-supplied public filings, not redistributed — no report text, chunks, generated data,
weights, adapters or zips are committed.
