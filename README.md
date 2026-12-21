# QLoRA Fine-Tuning of a Financial Domain LLM (Indian bank annual reports)

Fine-tune **Qwen2.5-1.5B-Instruct** (Apache-2.0) with **QLoRA** (4-bit NF4 base + LoRA adapters) on instruction data
grounded in the annual reports of five Indian banks (SBI, HDFC Bank, ICICI Bank, Axis Bank, Kotak Mahindra Bank;
FY2023–FY2026), and compare **base model vs fine-tuned model vs a RAG system** on the same 20-question benchmark.

The dataset contains **468 examples**: 418 teacher-generated examples that passed automated checks and 50 derived abstention examples. The report-level split contains 379 training, 43 validation and 46 test examples. QLoRA training and evaluation ran on a Colab T4 (run ended 24 Nov 2026, 22:55 UTC / 25 Nov IST).

## Live dashboard

**[Open the interactive results dashboard](https://qlora-fine-tuning-of-a-financial-domain-llm.streamlit.app/)**:
compare base, fine-tuned and RAG answers for all 20 benchmark questions, plus training curves,
metrics and error analysis. It shows recorded outputs from the evaluation runs; no model runs live
(a 1.5B model does not fit the free hosting tier). Source: branch `streamlit-cloud-demo`, `dashboard/`.

## Results (measured)

**Training** — Qwen2.5-1.5B-Instruct, 4-bit NF4 + LoRA r 16 on all linear layers (18.5 M trainable parameters):
72 steps / 3 epochs in **23 min** on a T4, **6.6 GB** peak GPU memory. Validation loss 0.188 → **0.148** (best, step 30,
kept) → 0.150; training loss kept falling → mild over-fitting after epoch 1.

**Benchmark** — the RAG project's 20 questions (17 answerable + 3 unanswerable; reference answers pending independent validation):

| System | Factually correct | Correct abstention (unanswerable) | Answers with unsupported numbers |
|---|---|---|---|
| Base 1.5B, closed-book | 0/17 | 0/3 | 17/20 |
| Fine-tuned 1.5B, closed-book | 0/17 (8 refusals) | **3/3** | **5/20** |
| Base 1.5B + RAG's sources | 9/17 | 0/3 | 4/20 |
| Fine-tuned 1.5B + RAG's sources | 9/17 | **3/3** | **2/20** |
| RAG (`qwen2.5:7b`, own retrieval) | **14/17** | 3/3 | 1/20 |

**What fine-tuning changed:** formatting (canonical source line 0 % → 98 % on unseen reports, ROUGE-L vs teacher
0.39 → 0.71) and calibration (correct refusals, far fewer invented numbers) — **not factual accuracy** (0/17 → 0/17
closed-book, 9/17 → 9/17 with identical sources). New failure mode: closed-book, the fine-tuned model attaches an
invented "Source:" line to its (wrong) answers. **RAG is ahead on accuracy (14/17 vs 9/17)**, but it uses a 7B
generator vs the 1.5B student, so **model size is a confounder**; fine-tuning is not shown to beat RAG.
Full analysis: [IMPLEMENTATION_REPORT.md §9](docs/IMPLEMENTATION_REPORT.md), per-question errors:
[results/evaluation/error_analysis.md](results/evaluation/error_analysis.md).

![benchmark](results/plots/benchmark_comparison.png)

## How it works

1. **Import (read-only)** chunk exports, gold pages, benchmark and saved answers from the separate RAG project
   ([Financial Document RAG with Retrieval Evaluation](https://github.com/divyansh2204-bit/Financial-Document-RAG-with-Retrieval-Evaluation)). Set `rag_project_dir` in `configs/data.yaml` to the local checkout containing the RAG exports. **Leakage exclusion before generation:** 1,000 of 16,128 chunks removed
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
                   build_dataset, package_training_inputs, train, make_plots, make_demo_dataset, build_notebooks
evaluation/        evaluate (generate answers), score (metrics + comparison tables), compare (CLI side-by-side)
notebooks/         01_generate_dataset_colab.ipynb, 02_train_qlora_colab.ipynb
configs/           data.yaml, generation.yaml, qlora_t4.yaml, smoke_cpu.yaml, eval.yaml
data/benchmark/    questions.json (20-question benchmark from the RAG project; reference answers pending independent validation)
data/demo/         demo_dataset.json — SYNTHETIC "Demo Bank" records for pipeline tests (fictional figures)
data/{source,rag,generation,dataset}/   generated / imported data (git-ignored)
colab_inputs/      zips to upload to Colab (git-ignored)
results/           results/colab/{generation,training}/ ← put the downloaded Colab zips here (git-ignored contents)
tests/             pytest suite (tiny random model, real tokenizer, mocked teacher; no GPU)
docs/              see below
```

## Local preparation (macOS, CPU)

These commands prepare the data and upload package; the full QLoRA training run requires the Colab GPU workflow linked below. Before importing, set `rag_project_dir` in `configs/data.yaml` and generate the required exports in the RAG project.

```bash
git clone https://github.com/divyansh2204-bit/QLoRA-Fine-Tuning-of-a-Financial-Domain-LLM.git
cd QLoRA-Fine-Tuning-of-a-Financial-Domain-LLM
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt && .venv/bin/pip install -e .
.venv/bin/python scripts/import_rag_sources.py        # needs the RAG project's exports (read-only)
.venv/bin/python scripts/build_generation_plan.py
.venv/bin/python scripts/package_generation_inputs.py  # -> colab_inputs/generation_inputs.zip
.venv/bin/python -m pytest -q                          # 179 tests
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
* [IMPLEMENTATION_REPORT.md](docs/IMPLEMENTATION_REPORT.md) — what was built, measured, fixed, and the results
* [COLAB_RUN_INSTRUCTIONS.md](docs/COLAB_RUN_INSTRUCTIONS.md) — dataset generation and QLoRA training instructions

## Licences and data

Code: this repository. Models: Qwen2.5-1.5B-Instruct and Qwen2.5-7B-Instruct, Apache-2.0 (verified on the model cards,
not gated). Annual reports: public filings supplied for the project, not redistributed — apart from 38 short evidence
quotes (~2,000 characters) in `data/benchmark/questions.json`, no report text is committed; nor are chunks, generated
data, weights, adapters or zips.
