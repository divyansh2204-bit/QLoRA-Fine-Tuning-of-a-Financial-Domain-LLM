#!/usr/bin/env python
"""PHASE C: build the validated dataset from the teacher outputs of notebook 01.

    .venv/bin/python scripts/build_dataset.py --generation-zip results/colab/generation/<zip>
    .venv/bin/python scripts/build_dataset.py --raw path/to/raw_generations.jsonl     # already unpacked

Steps: unpack -> build records -> per-record checks (fields, format, unit-aware numbers, source, leakage)
-> duplicate / near-duplicate removal -> derived abstention examples -> cap at max_final -> document-level split
-> cross-split overlap check -> write data/dataset/*.jsonl and results/dataset/dataset_report.{json,md}.
The checks are never loosened to reach a target size: the report states the real counts.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401

from finllm.colab import safe_unzip
from finllm.io_utils import load_yaml, read_jsonl, write_json, write_jsonl
from finllm.leakage import LeakageIndex
from finllm.paths import resolve
from finllm.source_import import load_benchmark
from finllm.splitting import cap_examples, derive_abstention_examples, split_records, split_stats
from finllm.validation import (build_record, failure_summary, find_duplicates, split_overlap_report,
                               validate_record)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--generation-zip")
    ap.add_argument("--raw")
    ap.add_argument("--out-dir", default="data/dataset")
    ap.add_argument("--report-dir", default="results/dataset")
    ap.add_argument("--max-final", type=int, default=500)
    args = ap.parse_args()
    cfg = load_yaml(resolve(args.config))
    o = {k: resolve(v) for k, v in cfg["outputs"].items()}
    if args.generation_zip:
        dest = resolve("data/generation/unpacked")
        safe_unzip(args.generation_zip, dest)
        raw_path = next(dest.rglob("raw_generations.jsonl"))
    elif args.raw:
        raw_path = Path(args.raw)
    else:
        sys.exit("give --generation-zip or --raw")
    plan = {p["id"]: p for p in read_jsonl(o["generation_plan"])}
    raw = {}
    for r in read_jsonl(raw_path):
        raw[r["id"]] = r            # last attempt wins
    unknown = sorted(set(raw) - set(plan))
    if unknown:
        sys.exit(f"{len(unknown)} generated ids are not in the plan (wrong plan file?): {unknown[:3]}")
    questions = load_benchmark(o["benchmark_copy"])
    gold = {(r["doc_id"], int(r["page"])): r["text"] for r in read_jsonl(o["gold_pages"])}
    lk = cfg["leakage"]
    leak = LeakageIndex.build(questions, gold, near_dup_threshold=lk["near_dup_threshold"],
                              shingle_n=lk["shingle_n"], min_answer_digits=lk["min_answer_digits"])
    eligible = read_jsonl(o["eligible_chunks"])
    chunk_texts = {c["chunk_id"]: c["text"] for c in eligible}

    # 1. per-record validation
    records = [validate_record(build_record(plan[i], raw[i]), leak=leak, chunk_texts=chunk_texts)
               for i in sorted(raw)]
    passed = [r for r in records if r["verification_status"] == "auto-checked"]
    # 2. duplicates among passed records
    dups = find_duplicates(passed)
    for r in passed:
        if r["id"] in dups:
            r["verification_status"] = "failed-check"
            r["checks"]["failures"].append(f"duplicate_of:{dups[r['id']]}")
    passed = [r for r in passed if r["verification_status"] == "auto-checked"]
    # 3. derived abstention examples (validated with the same checks)
    ab = cfg["abstention"]
    n_abs = round(ab["fraction"] * len(passed))
    abst = [validate_record(a, leak=leak, chunk_texts=chunk_texts)
            for a in derive_abstention_examples(passed, eligible, n_abs, seed=ab["seed"])]
    abst_ok = [a for a in abst if a["verification_status"] == "auto-checked"]
    final = cap_examples(passed + abst_ok, args.max_final, seed=cfg["splits"]["seed"])
    # 4. document-level split + cross-split overlap
    sp = cfg["splits"]
    splits = split_records(final, sp["validation_docs"], sp["test_docs"])
    overlap = split_overlap_report(splits, sp["near_dup_threshold"])
    removed_overlap = []
    if not overlap["clean"]:
        bad = {a for pair in overlap["near_duplicates"].values() for a, _ in pair}
        removed_overlap = sorted(bad)
        splits["train"] = [r for r in splits["train"] if r["id"] not in bad]
        overlap = split_overlap_report(splits, sp["near_dup_threshold"])
        if not overlap["clean"]:
            sys.exit(f"split overlap remains after removing train near-duplicates: {overlap}")
    # 5. write
    out = resolve(args.out_dir)
    write_jsonl(out / "all_candidates.jsonl", records + abst)
    for s, rs in splits.items():
        write_jsonl(out / f"{s}.jsonl", rs)
    rep = {
        "generated_candidates": len(raw), "plan_items": len(plan), "not_generated": len(set(plan) - set(raw)),
        "teacher_records_auto_checked_before_dedup": len(passed) + len(dups),
        "duplicates_removed": len(dups),
        "teacher_records_auto_checked": len(passed),
        "abstention_derived": len(abst), "abstention_auto_checked": len(abst_ok),
        "final_before_cap": len(passed) + len(abst_ok), "final": sum(len(v) for v in splits.values()),
        "max_final": args.max_final, "removed_cross_split_near_duplicates": removed_overlap,
        "target_300_500_met": 300 <= sum(len(v) for v in splits.values()) <= 500,
        "failures": failure_summary(records), "abstention_failures": failure_summary(abst) if abst else {},
        "final_categories": dict(Counter(r["task_category"] for v in splits.values() for r in v)),
        "splits": split_stats(splits), "split_overlap": {k: v for k, v in overlap.items()},
    }
    rd = resolve(args.report_dir)
    write_json(rd / "dataset_report.json", rep)
    md = ["# Dataset build report (generated by scripts/build_dataset.py)", "",
          f"* Teacher candidates generated: **{rep['generated_candidates']}** of {rep['plan_items']} planned",
          f"* Passed all automatic checks (before de-duplication): {rep['teacher_records_auto_checked_before_dedup']}",
          f"* Duplicates removed: {rep['duplicates_removed']}",
          f"* Derived abstention examples: {rep['abstention_auto_checked']} auto-checked of {rep['abstention_derived']}",
          f"* **Final examples: {rep['final']}** (target 300–500 met: {rep['target_300_500_met']})",
          f"* Splits: " + ", ".join(f"{k} {v['n']} ({', '.join(v['docs'])})" for k, v in rep["splits"].items()),
          f"* Cross-split overlap clean: {overlap['clean']}", "",
          "## Failure reasons (teacher candidates; a record can fail several checks)", "",
          "| Reason | Records |", "|---|---|"]
    md += [f"| {k} | {v} |" for k, v in rep["failures"]["failure_reasons"].items()]
    md += ["", "## Pass rate by category", "", "| Category | Candidates | Passed |", "|---|---|---|"]
    md += [f"| {c} | {v.get('_total', 0)} | {v.get('_passed', 0)} |" for c, v in rep["failures"]["by_category"].items()]
    (rd / "dataset_report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
