# Architecture

```
 bank-annual-report-rag (READ-ONLY)                 this project
 ─────────────────────────────────                  ─────────────────────────────────────────────────────────────
 data/processed/chunks/mpnet_c500.jsonl ─┐
 data/processed/pages.jsonl (gold pages)─┼─▶ scripts/import_rag_sources.py ──▶ data/source/eligible_chunks.jsonl
 data/benchmark/questions.json ──────────┤     (leakage exclusion BEFORE      data/source/gold_pages.jsonl
 results/answers/mpnet_1000_5_on_dense ──┘      generation, quality filters)  data/benchmark/questions.json
 data/processed/chunks/mpnet_c1000.jsonl ─────▶ (RAG's sources per question)   data/rag/{rag_outputs,benchmark_rag_contexts}.jsonl
                                                        │
                                   scripts/build_generation_plan.py (660 candidates, 5 task categories)
                                                        │
                                   scripts/package_generation_inputs.py ──▶ colab_inputs/generation_inputs.zip
                                                        │
          ┌────────────── Colab T4: notebooks/01 → scripts/generate_dataset.py (Qwen2.5-7B-Instruct, 4-bit) ───┐
          └────────────────────────────▶ generation_outputs_*.zip ──▶ results/colab/generation/ ◀───────────────┘
                                                        │
                    scripts/build_dataset.py (checks, dedup, abstention, document-level split, overlap, leakage)
                                                        │
                       data/dataset/{train,validation,test}.jsonl + results/dataset/dataset_report.md
                                                        │
                                   scripts/package_training_inputs.py ──▶ colab_inputs/training_inputs.zip
                                                        │
 ┌── Colab T4: notebooks/02 ─ evaluate base ─▶ train QLoRA (Qwen2.5-1.5B) ─▶ plots ─▶ evaluate fine-tuned ─▶ score ─┐
 └────────────────────────────▶ training_outputs_*.zip ──▶ results/colab/training/ ◀───────────────────────────────┘
                                                        │
                      evaluation/score.py --rag (same metrics for base / fine-tuned / saved RAG) ─▶ results/evaluation/
```

## Package `src/finllm`

| Module | Responsibility |
|---|---|
| `numbers.py` | number/unit/FY extraction; unit-aware grounding check (`check_grounding`) |
| `schema.py` | record schema, task categories, allowed verification statuses, canonical source line |
| `prompts.py` | student chat format (shared by training and inference); teacher prompts |
| `leakage.py` | `LeakageIndex`: gold pages, near-duplicates (shingles), gold quotes, answer figures/strings |
| `source_import.py` | chunk import interface, quality filters, chunk features, generation plan |
| `generation.py` | teacher output parsing; resumable batched generation loop |
| `validation.py` | per-record checks; duplicate detection; split-overlap report; failure summary |
| `splitting.py` | document-level split; derived abstention examples; deterministic capping |
| `tokenization.py` | chat-template tokenisation, prefix check, loss mask, padding collator |
| `training.py` | config validation, LoRA config, k-bit preparation, Trainer, JSONL logging, resume, adapter saving |
| `inference.py` | model/tokenizer loading (4-bit on CUDA, full precision on CPU/MPS), deterministic batched generation |
| `evaluation/` | `systems.py` (common interface: HF model, saved RAG, live RAG via its venv, pending), `metrics.py`, `runner.py` (resumable runs, scoring) |
| `plots.py`, `colab.py`, `io_utils.py`, `paths.py` | loss plot; GPU check, safe unzip, env metadata, output zip; JSONL with fsync/resume; paths |

Scripts in `scripts/` (data, training, packaging, notebook builder) and `evaluation/` (evaluate, score, compare)
are thin CLIs over the package. The notebooks call those scripts, so Colab runs the same tested code.

## Key design decisions

1. **One excerpt → one example**, with the excerpt in the prompt (`context`). The student learns to *read* an
   excerpt and answer with exact figures; closed-book use is evaluated but not trained.
2. **Strict, unit-aware number grounding** as the main automatic quality gate; failures are dropped, never "fixed".
3. **Leakage exclusion before generation**, re-checked on final records, with tests on synthetic and real data.
4. **Document-level splits** (reports), so train and test never share a report.
5. **Explicit loss masking** rather than a library flag, with a prefix check that raises on template mismatch.
6. **Same prompts, decoding and quantisation** for base and fine-tuned; RAG answers reused, never invented.
7. **Thin notebooks + resumable scripts**: append-and-fsync JSONL for generation/eval, Trainer checkpoints for
   training, optional "progress zip" to survive a recycled VM; no Drive, no secrets, no login.
8. **Honest labels**: `auto-checked` / `failed-check` only; gold answers keep NEEDS HUMAN VERIFICATION;
   GPU results were marked PENDING until the Colab run existed (now measured, IMPLEMENTATION_REPORT.md §9).

## Data that never enters git

Model weights, adapters, checkpoints, zips, `*.jsonl`, extracted report text (`data/source`, `data/rag`), generated
dataset files (`data/generation`, `data/dataset`), Colab outputs, `.env`, `.venv` — see `.gitignore`. The only data
files committed are the benchmark question file (also committed by the RAG project) and the synthetic demo dataset.
