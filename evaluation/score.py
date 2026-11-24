#!/usr/bin/env python
"""Score saved answers of all systems with the same deterministic metrics and write comparison tables.

    python evaluation/score.py --eval-dir outputs/eval --out-dir outputs/eval/scores      # in Colab (no RAG)
    .venv/bin/python evaluation/score.py --eval-dir results/colab/training/<unzipped>/eval \
        --rag data/rag/rag_outputs.jsonl --out-dir results/evaluation                     # Phase D, locally

RAG answers are read from the RAG project's saved outputs (never re-generated or invented). If they are missing,
the RAG column is reported as PENDING.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

import _bootstrap  # noqa: F401

from finllm.evaluation.metrics import summarise_benchmark, summarise_internal
from finllm.evaluation.runner import (benchmark_items, gold_texts_by_question, score_benchmark_rows,
                                      score_internal_rows)
from finllm.evaluation.systems import SavedRAGSystem
from finllm.io_utils import read_jsonl, write_json
from finllm.source_import import load_benchmark


def latest_rows(path: Path) -> list[dict]:
    rows = {}
    for r in read_jsonl(path):
        rows[r["item_id"]] = r
    return list(rows.values())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True, help="directory with <system>/<set>.jsonl")
    ap.add_argument("--benchmark", default="data/benchmark/questions.json")
    ap.add_argument("--rag-contexts", default="data/rag/benchmark_rag_contexts.jsonl")
    ap.add_argument("--gold-pages", default="data/source/gold_pages.jsonl")
    ap.add_argument("--test", default="data/dataset/test.jsonl")
    ap.add_argument("--rag", default=None, help="saved RAG outputs JSONL (optional)")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    ev = Path(args.eval_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    qs = load_benchmark(args.benchmark)
    rag_ctx = {r["qid"]: r["contexts"] for r in read_jsonl(args.rag_contexts)} if Path(args.rag_contexts).exists() else {}
    gold = gold_texts_by_question(qs, read_jsonl(args.gold_pages)) if Path(args.gold_pages).exists() else {}
    bench_rows, internal_rows = [], []
    for sysdir in sorted(p for p in ev.iterdir() if p.is_dir()):
        for s in ("benchmark_closed_book", "benchmark_rag_context"):
            f = sysdir / f"{s}.jsonl"
            if f.exists():
                bench_rows += score_benchmark_rows(latest_rows(f), qs, rag_contexts=rag_ctx, gold_texts=gold)
        f = sysdir / "internal_test.jsonl"
        if f.exists() and Path(args.test).exists():
            internal_rows += score_internal_rows(latest_rows(f), read_jsonl(args.test))
    rag_status = "not requested"
    if args.rag:
        if Path(args.rag).exists():
            rag = SavedRAGSystem(args.rag)
            items = benchmark_items(qs, "rag_own_retrieval")
            ans = rag.answer_batch(items)
            rows = [a.to_dict() | {"meta": i.meta} for i, a in zip(items, ans)]
            bench_rows += score_benchmark_rows(rows, qs, rag_contexts=rag_ctx, gold_texts=gold)
            rag_status = f"saved outputs: {args.rag}"
        else:
            rag_status = "PENDING — saved RAG outputs not found"
    summary = {"rag": rag_status, "benchmark": {}, "internal_test": {}}
    if bench_rows:
        df = pd.DataFrame(bench_rows)
        df.to_csv(out / "benchmark_scores.csv", index=False)
        for (system, mode), g in df.groupby(["system", "mode"]):
            summary["benchmark"][f"{system} | {mode}"] = summarise_benchmark(g.to_dict("records"))
    if internal_rows:
        di = pd.DataFrame(internal_rows)
        di.to_csv(out / "internal_test_scores.csv", index=False)
        for system, g in di.groupby("system"):
            summary["internal_test"][system] = summarise_internal(g.to_dict("records"))
    write_json(out / "summary.json", summary)
    lines = ["| System | Mode | Factually correct | Number match | Over-abstention | Correct abstention "
             "(unanswerable) | Answers w/ unsupported numbers | Format OK | Mean latency (s) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for k, v in summary["benchmark"].items():
        s, m = k.split(" | ")
        lines.append(f"| {s} | {m} | {v['factual_correct']} | {v['number_match']} | {v['over_abstention']} | "
                     f"{v['correct_abstention']} | {v['answers_with_unsupported_numbers']} | {v['format_ok']} | "
                     f"{v['mean_latency_s']} |")
    (out / "benchmark_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(json.dumps(summary["internal_test"], indent=1))


if __name__ == "__main__":
    main()
