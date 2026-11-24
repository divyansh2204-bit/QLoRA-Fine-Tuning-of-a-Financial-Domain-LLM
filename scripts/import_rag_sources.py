#!/usr/bin/env python
"""Import source chunks, gold pages, the benchmark and saved RAG outputs from the RAG project (READ-ONLY).

Nothing in the RAG project is modified or executed: its JSONL/JSON exports are only read. Outputs go to this
project's data/ (git-ignored, except the benchmark question file, which the RAG project itself commits).

    .venv/bin/python scripts/import_rag_sources.py [--config configs/data.yaml]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finllm.io_utils import iter_jsonl, load_yaml, sha256_file, write_json, write_jsonl  # noqa: E402
from finllm.leakage import LeakageIndex  # noqa: E402
from finllm.paths import resolve  # noqa: E402
from finllm.schema import context_header  # noqa: E402
from finllm.source_import import (export_eligible_chunks, gold_page_keys, load_benchmark,  # noqa: E402
                                  load_page_texts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    args = ap.parse_args()
    cfg = load_yaml(resolve(args.config))
    rag = resolve(cfg["rag_project_dir"])
    files = {k: rag / v for k, v in cfg["rag_files"].items()}
    for k, p in files.items():
        if not p.exists():
            sys.exit(f"missing RAG export '{k}': {p}. Build it in the RAG project first (see its README).")
    out = {k: resolve(v) for k, v in cfg["outputs"].items()}

    # 1. benchmark (copied verbatim; gold answers remain NEEDS HUMAN VERIFICATION)
    out["benchmark_copy"].parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(files["benchmark"], out["benchmark_copy"])
    questions = load_benchmark(out["benchmark_copy"])
    print(f"benchmark: {len(questions)} questions ({sum(q['answerable'] for q in questions)} answerable)")

    # 2. gold pages + leakage index
    wanted = gold_page_keys(questions)
    pages = load_page_texts(files["pages"], wanted)
    write_jsonl(out["gold_pages"], [{"doc_id": d, "page": p, "text": pages[(d, p)]} for d, p in sorted(pages)])
    lk = cfg["leakage"]
    leak = LeakageIndex.build(questions, pages, near_dup_threshold=lk["near_dup_threshold"],
                              shingle_n=lk["shingle_n"], min_answer_digits=lk["min_answer_digits"])
    print(f"gold pages: {len(wanted)}; answer-figure keys per bank: "
          f"{ {b: len(k) for b, k in leak.answer_keys.items()} }")

    # 3. eligible chunks (leakage exclusion BEFORE generation + quality filters)
    eligible, report = export_eligible_chunks(files["chunks"], leak, min_chars=cfg["selection"]["min_chars"])
    write_jsonl(out["eligible_chunks"], eligible)
    report["source_files"] = {k: {"path": str(p), "sha256": sha256_file(p)} for k, p in files.items()}
    report["answer_keys_per_bank"] = {b: sorted(k) for b, k in leak.answer_keys.items()}
    report["answer_strings_per_bank"] = {b: sorted(s) for b, s in leak.answer_strings.items()}
    write_json(out["leakage_report"], report)
    print(json.dumps({k: report[k] for k in ["chunks_total", "excluded_by_leakage_reason", "excluded_quality",
                                             "eligible"]}, indent=1))

    # 4. saved RAG outputs + the exact source texts the RAG generator saw (for the same-context comparison)
    rag_rows = list(iter_jsonl(files["rag_outputs"]))
    need = {c["chunk_id"] for r in rag_rows for c in r["retrieved_chunks"][: r.get("n_sources_in_prompt") or 0]}
    texts = {c["chunk_id"]: c for c in iter_jsonl(files["rag_context_chunks"]) if c["chunk_id"] in need}
    ctx_rows = []
    for r in rag_rows:
        used = r["retrieved_chunks"][: r.get("n_sources_in_prompt") or 0]
        ctx_rows.append({"qid": r["qid"], "question": r["question"], "rag_config": r["config"],
                         "contexts": [{"chunk_id": c["chunk_id"], "doc_id": c["doc_id"], "pages": c["pages"],
                                       "header": context_header({**texts[c["chunk_id"]]}),
                                       "text": texts[c["chunk_id"]]["text"]} for c in used]})
    write_jsonl(out["rag_outputs"], rag_rows)
    write_jsonl(out["rag_contexts"], ctx_rows)
    print(f"RAG saved outputs: {len(rag_rows)} answers; contexts: "
          f"{Counter(len(r['contexts']) for r in ctx_rows)} sources per question")


if __name__ == "__main__":
    main()
