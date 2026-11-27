# PROGRESS

Project: QLoRA fine-tuning of a small open-weight LLM on Indian bank annual-report data.
Authoritative spec: `docs/spec.md` (section 16 overrides sections 1–15).

## Phase plan

| Phase | Who | What | Status |
|---|---|---|---|
| A | Claude Code | Leakage-filtered chunk export → `colab_inputs/generation_inputs.zip`; generation prompts + task categories; notebook 01 (generation); validation, splitting, training config/script, notebook 02 (baseline → QLoRA → fine-tuned eval → plots → zip); inference + evaluation code; tests (tiny/mocked models); `docs/COLAB_RUN_INSTRUCTIONS.md` Part 1; docs drafts; git commit; private GitHub repo `QLoRA-Fine-Tuning-of-a-Financial-Domain-LLM`; push | done (see log) |
| B1 | Owner | Run notebook 01 on Colab T4, put its zip in `results/colab/generation/` | done (2026-11-24) |
| C (round 1) | Claude Code | Validate round 1, repair, quality checks; < 300 → regeneration plan + bundle + notebook mode | done (2026-11-25) |
| B1b | Owner | Run notebook 01 with `regeneration_inputs.zip`, put its zip in `results/colab/generation/` | done (2026-11-24) |
| C (round 2) | Claude Code | Merge round 2, all checks, splits, real counts → `colab_inputs/training_inputs.zip`; COLAB_RUN_INSTRUCTIONS Part 2; commit, push | done (2026-11-25) |
| B2 | Owner | Run notebook 02 on Colab T4, put its zip in `results/colab/training/` | done (2026-11-24) |
| D | Claude Code | Unpack, RAG comparison, error analysis, plots, finish docs with real results; commit, push | done (2026-11-25) |

All results are measured (Phase D complete). GPU-dependent results were marked PENDING until the Colab runs existed.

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
  https://github.com/divyansh2204-bit/QLoRA-Fine-Tuning-of-a-Financial-Domain-LLM (branch main). Pre-push forbidden-file check: clean.

- 2026-11-25 — **Phase C, round 1.** Zip `generation_outputs_20261124_192208.zip`: 660/660 generated (T4, 2,139 s,
  Python 3.13, pinned versions OK, plan SHA matches). Phase A checks reproduce Colab's 166/660.
- Disclosed repair: 145 items failing ONLY on missing bank/FY got "For <bank>'s <FY> annual report, …" from their own
  metadata (responses unchanged, `repaired_fields` recorded); all checks re-run on every item; 145/145 then passed.
- New quality checks (src/finllm/quality.py): metric mismatch, unsupported comparative (cue must be in the same source
  statement as the figures), unsupported direction, direction contradicts figures, compared figures not from one
  statement, comparison without two figures / without a comparison, target reported as actual, quantitative question
  without figure, instruction not a question; "this part/section" counts as referring to the excerpt.
  Development disclosure in docs/DATASET_DESIGN.md §8.2; checks frozen before the regeneration plan.
- Result: **248 teacher examples auto-checked (< 300)** + 30 derived abstention. Biggest removers: refers to the
  excerpt / "this part" 73, too short 73, number not grounded 69, unparseable 44 (42 nested-JSON summaries),
  unsupported comparative 39. Report: results/dataset/round1_report.md. No splits, no training zip.
- Regeneration: 412 failed items, prompt gen-v2 → `colab_inputs/regeneration_inputs.zip` (0.44 MB); notebook 01 has a
  regeneration mode; COLAB_RUN_INSTRUCTIONS.md Part 1b written. 158 tests pass.

- 2026-11-25 — **Phase C, round 2.** `regeneration_outputs_20261124_211839.zip`: 412/412 (gen-v2, T4, 1,597 s, plan SHA
  matches, 2 unparseable). Frozen checks (git diff vs e406bcd empty) on all 660: **420 teacher examples auto-checked**
  (248 round 1 + 172 round 2) + 50 derived abstention = **470 final**. Splits by report: train 383 / validation 42 /
  test 45; overlap clean; leakage 0. Largest removers: comparison without two figures 76, number not grounded 45,
  instruction not a question 41. 4 known weak records listed (DATASET_DESIGN.md §9.1), not removed.
- Verified: all splits tokenise (max 1,080 tokens, 0 dropped; 72 training steps); CPU smoke training on the real
  splits; full notebook-02 command sequence inside the unpacked bundle (tiny CPU model).
- `colab_inputs/training_inputs.zip` (0.73 MB) built; COLAB_RUN_INSTRUCTIONS.md Part 2 written.

- 2026-11-25 — **Rupee-glyph fix (before training).** `src/finllm/glyphs.py`: clear "H"-for-₹ cases (unit after,
  rupee marker, or formatted amount in a bank that uses "H" for ₹ — SBI/Kotak/Axis/HDFC) normalised to "₹" in
  instruction, response and grounding excerpt; half-years/H2H untouched; ambiguous → item excluded. Recorded in
  `normalised_fields`; disclosed in DATASET_DESIGN.md §10. Frozen checks re-run on everything: 6 candidates normalised
  (all accepted), 1 excluded (already failing), 3 abstention excerpts normalised; **counts unchanged: 470 =
  train 383 / validation 42 / test 45**; 0 final instructions/answers with "H"+number. Training zip rebuilt;
  COLAB_RUN_INSTRUCTIONS Part 2 updated. 178 tests pass.

- 2026-11-25 — **Owner exclusions.** The 2 misleading records of DATASET_DESIGN.md §9.1 (truncated "₹ 10";
  "₹74,146.59" without "crore") excluded via `configs/exclusions.yaml` (`excluded:owner_decision`). Frozen checks re-run:
  418 teacher + 50 abstention = **468; train 379 / validation 43 / test 46**. Training zip rebuilt; COLAB_RUN_INSTRUCTIONS
  Part 2 updated. 178 tests pass.

- 2026-11-25 — **Phase D.** `training_outputs_20261124_225500.zip` unpacked (git-ignored). Verified: input manifest
  379 / 43 / 46 and SHA-256 of splits, configs, benchmark and RAG contexts equal the local files; 0 conversations
  dropped. Training: 72 steps, 1,376 s (23 min), peak 6.59 GB, train loss 0.713 → ~0.05–0.09, val 0.188 → 0.1476
  (best, step 30, kept) → 0.150. Benchmark (17 answerable / 3 unanswerable): factual correct base 0 → FT 0 closed-book,
  9 → 9 with RAG's sources; RAG 7B 14. Correct abstention 0/3 → 3/3; answers with unsupported numbers 17 → 5
  (closed-book), 4 → 2 (with sources). Internal test: source line 0 % → 98 %, ROUGE-L 0.39 → 0.71. Colab scores
  reproduced locally exactly. Error analysis: results/evaluation/error_analysis.md (fabricated "Source:" lines
  closed-book = new failure mode). Plots: results/plots/. Fixed: NaN aggregation in summarise_internal (test added).
  All docs updated with measured results; conclusion: gains in formatting + abstention, not factual accuracy; RAG ahead
  on accuracy, confounded by model size (7B vs 1.5B).

## Next (optional, owner)
- Verify the 20 benchmark gold answers against the PDFs (NEEDS HUMAN VERIFICATION) and re-run `evaluation/score.py`.
- Possible follow-ups (not done): closed-book refusal examples in training (to stop fabricated source lines), a
  2-epoch schedule, a size-matched 7B student, the fine-tuned model as the RAG generator, several seeds.
