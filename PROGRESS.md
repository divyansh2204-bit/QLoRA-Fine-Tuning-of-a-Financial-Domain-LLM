# PROGRESS

Project: QLoRA fine-tuning of a small open-weight LLM on Indian bank annual-report data.
Authoritative spec: `docs/spec.md` (section 16 overrides sections 1–15).

## Phase plan

| Phase | Who | What | Status |
|---|---|---|---|
| A | Claude Code | Leakage-filtered chunk export → `colab_inputs/generation_inputs.zip`; generation prompts + task categories; notebook 01 (generation); validation, splitting, training config/script, notebook 02 (baseline → QLoRA → fine-tuned eval → plots → zip); inference + evaluation code; tests (tiny/mocked models); `docs/COLAB_RUN_INSTRUCTIONS.md` Part 1; docs drafts; git commit; private GitHub repo `banking-llm-qlora-finetune`; push | done (see log) |
| B1 | Owner | Run notebook 01 on Colab T4, put its zip in `results/colab/generation/` | **NEXT** |
| C | Claude Code | Unpack, validate, dedupe, leakage checks, splits, real counts → `colab_inputs/training_inputs.zip`; COLAB_RUN_INSTRUCTIONS Part 2; commit, push | waiting |
| B2 | Owner | Run notebook 02 on Colab T4, put its zip in `results/colab/training/` | waiting |
| D | Claude Code | Unpack, RAG comparison, error analysis, plots, finish docs with real results; commit, push | waiting |

All GPU-dependent results are **PENDING — not yet run** until Phase D.

## Log
- 2026-11-24: git initialised; PROGRESS.md created.
- 2026-11-24: hardware inspected (Apple Silicon arm64, 16 GB RAM, MPS, no CUDA; 351 GB free). Python 3.12 venv in
  `.venv` (torch 2.14.1, transformers 5.22.2, peft 0.21.3, accelerate 1.15.0, datasets 5.1.0, bitsandbytes 0.50.2).
- Models chosen and licences checked on the HF model cards: student Qwen/Qwen2.5-1.5B-Instruct, teacher
  Qwen/Qwen2.5-7B-Instruct — both Apache-2.0, not gated, revisions pinned. Qwen2.5-3B rejected (Qwen Research licence).
- RAG project read (README, chunk export, `answer()` interface, saved benchmark outputs exist). Nothing modified there;
  none of its code executed (only its JSON/JSONL exports were read).
- Import + leakage exclusion BEFORE generation: 16,128 chunks → 1,000 excluded for leakage, 6,756 for quality,
  8,372 eligible. 37 gold pages exported. Tests prove the exclusion (synthetic + real data).
- Generation plan: 660 candidates (fact 220, comparison 140, unit 80, summary 110, terminology 110), 32–34 per report.
- Built: prompts + categories, validation, dedup, derived abstention, document-level splits, overlap checks,
  tokenisation with loss masking, QLoRA config + training script (resume, idempotent), inference, evaluation
  interface (base / fine-tuned / saved RAG / live RAG via its own venv / pending), scoring, plots, CLI comparison,
  notebooks 01 and 02, `colab_inputs/generation_inputs.zip` (0.63 MB).
- Verified locally: 122 tests pass; CPU smoke training with a tiny random model; real generation code path with
  Qwen2.5-0.5B-Instruct (local smoke only); Phase C dry run on the real plan with a mock teacher; saved RAG outputs
  re-scored = 14/17 factual, 3/3 abstention (matches the RAG project).
- Bugs found and fixed: JSONL append after a crash could lose a record; re-running a finished training could train
  extra steps; table chunks never eligible; false leakage hit from the metadata source line.
- Docs written (results sections PENDING). COLAB_RUN_INSTRUCTIONS.md Part 1 written.

- Phase A committed (e4cbf83); new PRIVATE repo created and pushed:
  https://github.com/divyansh2204-bit/banking-llm-qlora-finetune (branch main). Pre-push forbidden-file check: clean.

## Next
- **Owner (Phase B1):** run `notebooks/01_generate_dataset_colab.ipynb` on a Colab T4 with
  `colab_inputs/generation_inputs.zip` (steps: docs/COLAB_RUN_INSTRUCTIONS.md Part 1, ≈1–1.75 h), put the downloaded
  `generation_outputs_*.zip` in `results/colab/generation/`, then ask for Phase C.
- Owner (any time): verify the 20 benchmark gold answers against the PDFs (NEEDS HUMAN VERIFICATION).
