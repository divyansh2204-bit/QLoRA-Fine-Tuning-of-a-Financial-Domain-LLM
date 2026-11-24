# evaluation/

Command-line entry points over `src/finllm/evaluation` (methodology: `docs/EVALUATION_METHODOLOGY.md`).

| Script | Does | Needs |
|---|---|---|
| `evaluate.py` | generates answers of the base (`--system base`) or fine-tuned (`--system finetuned --adapter …`) model on `benchmark_closed_book`, `benchmark_rag_context`, `internal_test`; resumable JSONL per set | CUDA for the 4-bit model (Colab); `--model-config configs/smoke_cpu.yaml` for a CPU smoke run |
| `score.py` | scores every system's saved answers with the same deterministic metrics; adds the saved RAG answers with `--rag`; writes `benchmark_scores.csv`, `internal_test_scores.csv`, `summary.json`, `benchmark_table.md` | no model |
| `compare.py` | side-by-side answers for one question: base vs fine-tuned (live, GPU) or from saved eval outputs (`--from-eval-dir`, works offline), plus the saved RAG answer for benchmark ids | GPU only for live mode |

Results (measured): `results/evaluation/` (scores, `benchmark_table.md`, `error_analysis.md`) and
`docs/IMPLEMENTATION_REPORT.md` §9.
