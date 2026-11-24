# CLAUDE CODE TASK: BUILD A COMPLETE QLORA FINE-TUNING PROJECT

You are an autonomous machine learning engineer specialising in large language models, parameter-efficient fine-tuning, experiment tracking, and reproducible training.

Build a complete GitHub-ready project from scratch.

**Project name:** QLoRA Fine-Tuning of a Financial Domain LLM

**Repository folder:** `financial-llm-qlora-finetuning`

The development environment is VS Code on a MacBook.

Google Colab with a T4 GPU may be used for actual training.

Work autonomously. Do not stop after creating a notebook or project skeleton.

## 1. Objective

Fine-tune an open-weight language model on financial-domain instruction data using QLoRA.

Compare:

1. Base model.
2. QLoRA fine-tuned model.
3. Financial document RAG baseline.

The project must demonstrate genuine understanding of model training and reproducible evaluation.

## 2. Technology stack

Use:

- Python
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- PEFT
- BitsAndBytes
- TRL, if appropriate
- Unsloth, if compatible
- Google Colab
- Pandas
- Matplotlib
- Pytest

Use free/open-weight models with licences appropriate for the intended use.

Do not use paid training services.

## 3. Hardware strategy

First inspect the available hardware.

Do not assume that CUDA or NVIDIA GPUs are available on macOS.

Create:

- A local CPU-compatible development and smoke-testing path.
- A Google Colab training notebook.
- A GPU training configuration.
- An inference and evaluation script.

Prefer a suitable 1–3B parameter model initially.

Make model size configurable.

A 7B model is optional and must not be claimed as trained unless actual training succeeds.

Do not download multi-gigabyte model weights without checking resource availability.

## 4. Dataset

Create approximately 300–500 high-quality financial instruction-response examples.

Prefer financial documents from the Financial Document RAG project.

However, this repository must remain independently reproducible.

Provide a documented dataset import interface and a small synthetic or public demonstration dataset for pipeline testing.

The main dataset should be generated from verified financial sources.

Each example should include:

- Instruction
- Optional context
- Target response
- Source document reference
- Task category
- Verification status

Do not fabricate verified financial facts.

If automatic generation uses a larger teacher model, disclose the possibility of knowledge distillation.

## 5. Dataset validation

Implement checks for:

- Missing fields
- Duplicate instructions
- Invalid response formatting
- Unsupported numerical claims
- Source references
- Near-duplicate leakage
- Train-validation-test overlap

Create reproducible splits.

Prefer document-level separation where practical.

Do not use held-out evaluation examples during training.

## 6. Baseline model

Implement base-model inference before fine-tuning.

Create a consistent evaluation interface.

Save baseline responses and metadata.

Use deterministic generation settings where appropriate.

## 7. QLoRA configuration

Implement:

- 4-bit quantisation
- Appropriate quantisation configuration
- LoRA adapters
- Configurable LoRA rank
- LoRA alpha
- Target modules
- Dropout
- Learning rate
- Epochs
- Batch size
- Gradient accumulation
- Maximum sequence length
- Optimiser
- Random seed

Use configurations compatible with the chosen model and available GPU.

Explain all configuration values in documentation.

## 8. Training pipeline

Create:

- Dataset preprocessing script
- Tokenisation and chat-template handling
- Training configuration
- Training script
- Colab notebook
- Checkpoint saving
- Adapter saving
- Training logs
- Loss visualisation

Ensure labels and loss masking are appropriate for the training objective.

Do not silently train on incorrectly formatted conversations.

## 9. Inference

Implement loading of:

- Base model
- Fine-tuned adapter
- Tokeniser
- Generation configuration

Create a simple command-line or Streamlit interface for comparing model responses.

## 10. Evaluation

Create approximately 20 held-out financial questions with verified reference answers.

Evaluate:

- Factual correctness
- Numerical correctness
- Response formatting
- Unsupported claims
- Abstention
- Latency, if measurable

Build a common interface for comparing the base model, fine-tuned model, and RAG system.

If the RAG system is unavailable, provide an adapter interface and document the pending comparison rather than fabricating RAG outputs.

## 11. Experimental analysis

Save actual training and evaluation results.

Generate:

- Training loss curve
- Validation loss curve, if available
- Model comparison table
- Error analysis
- Example response comparisons

Explain whether improvements are primarily in formatting, domain terminology, or factual accuracy.

Do not claim that fine-tuning necessarily outperforms RAG.

## 12. Testing

Create tests for:

- Dataset schema
- Data splitting
- Leakage checks
- Tokenisation
- Training configuration
- Adapter configuration
- Evaluation metrics
- Response formatting

Use tiny models or mocked components for local tests.

## 13. Repository requirements

Create:

- `src/`
- `data/`
- `configs/`
- `notebooks/`
- `scripts/`
- `evaluation/`
- `tests/`
- `results/`
- `docs/`
- `README.md`
- Dependency files
- `.gitignore`

Do not commit large model weights or private credentials.

## 14. Documentation

Create:

- `docs/ARCHITECTURE.md`
- `docs/PROJECT_EXPLANATION.md`
- `docs/QLORA_CONCEPTS.md`
- `docs/TRAINING_GUIDE.md`
- `docs/EVALUATION_METHODOLOGY.md`
- `docs/INTERVIEW_PREPARATION.md`
- `docs/IMPLEMENTATION_REPORT.md`

Explain transformers, quantisation, LoRA, QLoRA, adapters, training loss, hyperparameters, and model evaluation.

Include at least 25 technical interview questions.

## 15. Completion criteria

The project must contain an executable training pipeline, Colab notebook, validated dataset format, inference scripts, evaluation framework, and automated tests.

If no compatible GPU is available, complete all local development and smoke tests, but clearly mark full training and GPU-dependent results as pending.

Do not pretend that writing a training notebook means the model has been trained.

At completion, provide exact Colab execution instructions, required resources, completed tests, and unverified tasks.

Begin implementation immediately.

## 16. Environment, data and workflow specifics (added by project owner)

This section overrides any conflicting instruction in sections 1–15.

### Environment
- macOS (Apple Silicon, 16 GB RAM), no NVIDIA GPU. Create the virtual environment
  in `.venv` with Python 3.12 (`python3.12 -m venv .venv`), NOT the system Python 3.15.
  BitsAndBytes 4-bit and CUDA are not available locally: local work uses a tiny
  model or mocks on CPU/MPS only.
- ALL GPU work runs in Google Colab (free T4 GPU) and is executed by ME, not by
  you: dataset generation (notebook 01) and training + evaluation (notebook 02).
- Do NOT use, create, or modify anything in PostgreSQL.
- The workspace already contains `docs/spec.md`. Do not delete or modify it.

### Models
- Student (fine-tuned) model: a 1–3B instruction-tuned open-weight model whose
  licence permits this use and that is NOT gated (no Hugging Face login needed).
- Teacher (dataset generation) model: an open-weight, NOT gated instruction model
  of up to ~7B that fits a T4 in 4-bit.
- Verify both licences on their model cards and record them in the docs. Make
  both model names configurable. Disclose teacher-generated data as possible
  knowledge distillation.

### Source data: the RAG project (read-only)
- The RAG project is at `~/Desktop/bank-annual-report-rag`: 20 annual reports
  (SBI, HDFC Bank, ICICI Bank, Axis Bank, Kotak Mahindra Bank; FY2023–FY2026).
  Read its README to find its chunk export (JSONL with metadata) and its
  `answer(question)` interface. NEVER modify anything in that folder.
- Run anything from that project with ITS OWN `.venv`; do not install its
  dependencies into this project.
- Copy only what you need into this project's `data/` and document the import step.

### Dataset rules and honesty
- Target 300–500 final examples, each grounded in one specific source chunk
  (bank, FY, page). Generate more candidates than needed (e.g. ~600) to allow
  for failures.
- Automatically check every example: every number in the response must appear in
  its source chunk with the same unit (₹ crore vs ₹ billion matters — ICICI often
  reports in billion). Drop or flag failures. Set verification_status to
  "auto-checked" or "failed-check" — never "verified". If fewer than 300 pass,
  report the real number; never loosen the checks to reach a target.
- Held-out evaluation: reuse the RAG project's 20-question benchmark (gold answers
  are marked NEEDS HUMAN VERIFICATION) so base / fine-tuned / RAG are compared on
  the same questions. Exclude every chunk from the gold pages, plus
  near-duplicates, BEFORE generation, and test that this leakage check works.
  Prefer a document-level split for train/validation.
- In the RAG comparison, note that RAG uses `qwen2.5:7b` while the fine-tuned model
  is 1–3B, so model size is a confounder. Use the RAG project's saved benchmark
  outputs if they exist; otherwise run its `answer()` with its own venv.
- Never describe anything you wrote as "hand-written", "manually verified", or
  "human-reviewed".

### Colab notebook requirements (both notebooks)
- Install pinned dependencies; load inputs from ONE zip file that I upload through
  the Colab file browser (no Google Drive, no secrets, no Hugging Face login).
- Check that a GPU is present and stop with a clear message if not.
- Save progress incrementally and support RESUMING after a disconnect (e.g. skip
  already-generated items / resume from the last checkpoint).
- Package all outputs into ONE zip and print its name at the end for me to download.

### Phased workflow (IMPORTANT — stop at each STOP)
- PHASE A (you, now): export the eligible source chunks (after leakage exclusion)
  and package them as `colab_inputs/generation_inputs.zip`. Write the generation
  prompts and task categories. Build `notebooks/01_generate_dataset_colab.ipynb`.
  Also build everything else that can be built now: validation, splitting,
  training config and script, `notebooks/02_train_qlora_colab.ipynb` (baseline
  evaluation → QLoRA training → fine-tuned evaluation → loss plots → output zip),
  inference and evaluation code, and tests with tiny/mocked models. Write
  `docs/COLAB_RUN_INSTRUCTIONS.md` Part 1 (generation run: exact steps, expected
  runtime, where to put the downloaded zip: `results/colab/generation/`).
  Commit, create the repo, push. Record in PROGRESS.md. STOP.
- PHASE B1 (me): run notebook 01 in Colab and place its zip in
  `results/colab/generation/`.
- PHASE C (you, when I ask): unpack, run all validation checks, deduplicate,
  leakage checks, create splits, report real counts and failure reasons, package
  `colab_inputs/training_inputs.zip`, write COLAB_RUN_INSTRUCTIONS.md Part 2
  (training run; where to put the zip: `results/colab/training/`). Commit, push. STOP.
- PHASE B2 (me): run notebook 02 in Colab and place its zip in
  `results/colab/training/`.
- PHASE D (you, when I ask): unpack, RAG comparison, error analysis, plots, finish
  all docs with REAL results, commit, push.
- Until Phase D, mark all GPU-dependent results "PENDING — not yet run".

### Workflow rules
- Initialise git at the start. Commit after each completed phase with a clear
  message. At the end of Phase A, create a NEW PRIVATE GitHub repo named
  `banking-llm-qlora-finetune` with `gh` and push; later phases push normally.
- NEVER push to, modify, or delete any existing GitHub repository. NEVER use
  `git push --force` or `--force-with-lease`. If the repo name is already taken
  or any push fails, stop, record it in PROGRESS.md, and leave the push to me.
- Never commit model weights, adapters, checkpoints, any zip files, extracted
  report text, generated dataset files, `.env`, or `.venv/`. Before every push,
  run `git ls-files | grep -Ei '\.safetensors$|\.bin$|\.pt$|\.gguf$|\.zip$|\.jsonl$|(^|/)\.env$|\.venv'`
  and push only if it prints nothing. (Tiny synthetic test fixtures may be
  committed only if they use a different extension or are explicitly whitelisted
  in .gitignore and clearly labelled synthetic.)
- Maintain `PROGRESS.md`: after each step, record what is done and what is next.
- Screenshots are optional. If capturing them needs system permissions, skip them.