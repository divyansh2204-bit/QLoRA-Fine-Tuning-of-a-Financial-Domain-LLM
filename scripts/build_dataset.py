#!/usr/bin/env python
"""PHASE C: build the validated dataset from the teacher outputs of notebook 01.

    .venv/bin/python scripts/build_dataset.py --generation-zip results/colab/generation/<zip>
    .venv/bin/python scripts/build_dataset.py --raw path/to/raw_generations.jsonl [--raw more.jsonl]

Steps
 1. build a record per generated item and run ALL per-record checks (fields, format, unit-aware numbers, source,
    leakage, Phase C quality checks);
 2. disclosed repair: items whose ONLY failures are a missing bank and/or FY in the instruction get the bank and FY
    from their own source metadata prefixed to the instruction (responses never changed, `repaired_fields` recorded);
 3. re-run ALL checks on EVERY item;
 4. exact / near-duplicate instruction removal;
 5. derived abstention examples (validated with the same checks);
 6. if >= --min-final teacher examples passed: cap, document-level split, cross-split overlap check, write splits.
    Otherwise splits are NOT written (no training zip): see scripts/build_regeneration_plan.py.
The checks are never loosened to reach a target size: the report states the real counts.

Several --raw files (or zips) can be given; for an id present in more than one, the LAST file wins, so
regenerated items replace the original attempt.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401

from finllm.colab import safe_unzip
from finllm.glyphs import RULE_VERSION as GLYPH_RULE, bank_of, banks_using_h, normalise, normalise_record
from finllm.io_utils import load_yaml, read_jsonl, write_json, write_jsonl
from finllm.leakage import LeakageIndex
from finllm.paths import resolve
from finllm.repair import is_repairable, repair_instruction
from finllm.source_import import load_benchmark
from finllm.splitting import cap_examples, derive_abstention_examples, split_records, split_stats
from finllm.validation import (build_record, failure_summary, find_duplicates, response_body, split_overlap_report,
                               validate_record)

# order in which a failing record is attributed to ONE check (the first one it fails) in the removal waterfall:
# substantive content checks first, then format, then the (repairable) missing bank/FY
WATERFALL = [
    ("excluded by owner decision (configs/exclusions.yaml)", ("excluded:owner_decision",)),
    ("ambiguous 'H' rupee glyph (excluded)", ("excluded:ambiguous_H_glyph",)),
    ("parse / missing fields", ("parse", "missing_fields")),
    ("leakage", ("leakage:",)),
    ("source reference", ("bad_page_range", "pages_inconsistent", "chunk_doc_mismatch", "unknown_chunk",
                          "context_differs_from_chunk")),
    ("number not grounded (value + unit)", ("response_number_not_grounded", "instruction_number_not_grounded")),
    ("metric mismatch (quality)", ("quality:metric_mismatch",)),
    ("unsupported comparative claim (quality)", ("quality:unsupported_comparative",)),
    ("unsupported direction (quality)", ("quality:unsupported_direction",)),
    ("target reported as actual (quality)", ("quality:target_as_actual",)),
    ("direction contradicts figures (quality)", ("quality:comparative_direction_contradicts_figures",)),
    ("compared figures not from same statement (quality)", ("quality:compared_figures_not_from_same_statement",)),
    ("comparison without two figures (quality)", ("quality:comparison_without_two_figures",)),
    ("comparison that compares nothing (quality)", ("quality:comparison_without_comparison",)),
    ("quantitative question without figure (quality)", ("quality:quantitative_question_without_figure",)),
    ("instruction not a question (quality)", ("quality:instruction_not_a_question",)),
    ("teacher declined", ("teacher_declined",)),
    ("chat / JSON artefact", ("chat_or_json_artefact",)),
    ("self-added citation", ("self_added_citation",)),
    ("response length", ("response_length",)),
    ("summary bullets", ("summary_bullets",)),
    ("terminology term missing", ("term_not_mentioned",)),
    ("instruction refers to 'the excerpt'", ("instruction_refers_to_excerpt",)),
    ("other format", ("unknown_category", "source_line_missing_or_wrong", "abstention_template",
                      "abstention_has_source_line")),
    # last: the only repairable failure; items still failing it also fail something above OR were not repairable
    ("instruction missing bank / FY", ("instruction_missing_bank", "instruction_missing_fy")),
    ("duplicate instruction", ("duplicate_of",)),
]


def attribute(failures: list[str]) -> str:
    for name, prefixes in WATERFALL:
        if any(f.startswith(prefixes) for f in failures):
            return name
    return "other: " + ",".join(sorted(failures))


def check_counts(records: list[dict]) -> dict[str, int]:
    """Non-exclusive: number of records failing each check group."""
    out = {}
    for name, prefixes in WATERFALL:
        out[name] = sum(1 for r in records if any(f.startswith(prefixes) for f in r["checks"]["failures"]))
    return out


def _rel(p: Path) -> str:
    """Project-relative path for reports (no absolute local paths in committed files)."""
    try:
        return str(Path(p).resolve().relative_to(resolve(".").resolve()))
    except ValueError:
        return Path(p).name


def load_raw(paths: list[Path]) -> dict[str, dict]:
    raw: dict[str, dict] = {}
    for p in paths:
        for r in read_jsonl(p):
            r["_raw_file"] = p.name
            raw[r["id"]] = r                 # later files (regeneration) replace earlier attempts
    return raw


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--generation-zip", nargs="*", default=[])
    ap.add_argument("--raw", nargs="*", default=[])
    ap.add_argument("--out-dir", default="data/dataset")
    ap.add_argument("--report-dir", default="results/dataset")
    ap.add_argument("--max-final", type=int, default=500)
    ap.add_argument("--min-final", type=int, default=300)
    ap.add_argument("--no-repair", action="store_true")
    ap.add_argument("--exclusions", default="configs/exclusions.yaml")
    ap.add_argument("--examples", type=int, default=10)
    args = ap.parse_args()
    cfg = load_yaml(resolve(args.config))
    o = {k: resolve(v) for k, v in cfg["outputs"].items()}
    raw_paths = [Path(p) for p in args.raw]
    for i, z in enumerate(args.generation_zip):
        dest = resolve(f"data/generation/unpacked_{i}" if i else "data/generation/unpacked")
        safe_unzip(z, dest)
        raw_paths.append(next(dest.rglob("raw_generations.jsonl")))
    if not raw_paths:
        sys.exit("give --generation-zip or --raw")
    plan = {p["id"]: p for p in read_jsonl(o["generation_plan"])}
    raw = load_raw(raw_paths)
    unknown = sorted(set(raw) - set(plan))
    if unknown:
        sys.exit(f"{len(unknown)} generated ids are not in the plan (wrong plan file?): {unknown[:3]}")
    questions = load_benchmark(o["benchmark_copy"])
    gold = {(r["doc_id"], int(r["page"])): r["text"] for r in read_jsonl(o["gold_pages"])}
    lk = cfg["leakage"]
    leak = LeakageIndex.build(questions, gold, near_dup_threshold=lk["near_dup_threshold"],
                              shingle_n=lk["shingle_n"], min_answer_digits=lk["min_answer_digits"])
    eligible = read_jsonl(o["eligible_chunks"])
    # 0. rupee-glyph normalisation "H" -> "₹" (finllm.glyphs): the SAME function is applied to the grounding excerpts,
    #    the record contexts/instructions/responses and the abstention pool, so grounding still matches.
    h_banks = banks_using_h((c["doc_id"], c["text"]) for c in eligible)
    pool, pool_ambiguous = [], 0
    for c in eligible:
        original = dict(c)                            # abstention contexts start from the ORIGINAL text, so that
        c["text"], _, amb = normalise(c["text"], bank_of(c["doc_id"]) in h_banks)   # normalise_record records it
        if amb:
            pool_ambiguous += 1                       # never used as an abstention context
        else:
            pool.append(original)
    chunk_texts = {c["chunk_id"]: c["text"] for c in eligible}

    excl_path = resolve(args.exclusions)
    exclusions = {e["id"]: e["reason"] for e in (load_yaml(excl_path).get("exclude") or [])} if excl_path.exists() else {}
    missing_excl = sorted(set(exclusions) - set(plan))
    if missing_excl:
        sys.exit(f"exclusion ids not in the plan: {missing_excl}")

    def validate(r):
        r = validate_record(r, leak=leak, chunk_texts=chunk_texts)
        if r["id"] in exclusions:
            r["verification_status"] = "failed-check"
            r["checks"]["failures"].append("excluded:owner_decision")
            r["exclusion_reason"] = exclusions[r["id"]]
        if r.get("glyph_ambiguous"):
            r["verification_status"] = "failed-check"
            r["checks"]["failures"].append("excluded:ambiguous_H_glyph")
        return r

    # 1. all checks on every item (after glyph normalisation)
    records = [validate(normalise_record(build_record(plan[i], raw[i]), bank_of(plan[i]["doc_id"]) in h_banks))
               for i in sorted(raw)]
    for r in records:
        r["generation"]["raw_file"] = raw[r["id"]].get("_raw_file")
        r["generation"]["prompt_version"] = raw[r["id"]].get("prompt_version")
    before_repair = {r["id"]: list(r["checks"]["failures"]) for r in records}
    pass_before_repair = sum(r["verification_status"] == "auto-checked" for r in records)
    # 2. disclosed repair (instruction only) -> 3. re-run ALL checks on EVERY item
    repaired = []
    if not args.no_repair:
        for r in records:
            if is_repairable(r["checks"]["failures"]):
                repair_instruction(r)
                repaired.append(r["id"])
    records = [validate(r) for r in records]
    repaired_pass = sum(1 for r in records if r["id"] in set(repaired) and r["verification_status"] == "auto-checked")
    # 4. duplicates among passing records
    passed = [r for r in records if r["verification_status"] == "auto-checked"]
    dups = find_duplicates(passed)
    for r in passed:
        if r["id"] in dups:
            r["verification_status"] = "failed-check"
            r["checks"]["failures"].append(f"duplicate_of:{dups[r['id']]}")
    passed = [r for r in records if r["verification_status"] == "auto-checked"]
    waterfall = Counter(attribute(r["checks"]["failures"]) for r in records if r["verification_status"] != "auto-checked")
    # 5. derived abstention
    ab = cfg["abstention"]
    abst = [validate(normalise_record(a, bank_of(a["source"]["doc_id"]) in h_banks))
            for a in derive_abstention_examples(passed, pool, round(ab["fraction"] * len(passed)), seed=ab["seed"])]
    abst_ok = [a for a in abst if a["verification_status"] == "auto-checked"]
    out = resolve(args.out_dir)
    write_jsonl(out / "all_candidates.jsonl", records + abst)
    enough = len(passed) >= args.min_final
    rep = {
        "raw_files": [_rel(p) for p in raw_paths],
        "generated_candidates": len(raw), "plan_items": len(plan), "not_generated": len(set(plan) - set(raw)),
        "passed_before_repair": pass_before_repair,
        "repaired_instruction": len(repaired), "repaired_and_then_passed_all_checks": repaired_pass,
        "passed_after_repair_before_dedup": len(passed) + len(dups), "duplicates_removed": len(dups),
        "teacher_records_auto_checked": len(passed),
        "abstention_derived": len(abst), "abstention_auto_checked": len(abst_ok),
        "min_final": args.min_final, "teacher_target_met": enough,
        "owner_exclusions": {i: {"reason": exclusions[i],
                                 "other_failures": [f for f in next(r for r in records if r["id"] == i)["checks"]["failures"]
                                                    if f != "excluded:owner_decision"]} for i in sorted(exclusions)},
        "glyph_normalisation": {
            "rule": GLYPH_RULE, "banks_using_H_for_rupee": sorted(h_banks),
            "candidates_normalised": sum(1 for r in records if r.get("normalised_fields")),
            "candidates_normalised_by_field": dict(Counter(f for r in records for f in r.get("normalised_fields", []))),
            "candidates_excluded_ambiguous": sum(1 for r in records if r.get("glyph_ambiguous")),
            "excluded_ids": sorted(r["id"] for r in records if r.get("glyph_ambiguous")),
            "accepted_normalised": sum(1 for r in passed if r.get("normalised_fields")),
            "accepted_normalised_ids": sorted(r["id"] for r in passed if r.get("normalised_fields")),
            "abstention_normalised_ids": sorted(a["id"] for a in abst if a.get("normalised_fields")),
            "eligible_chunks_with_ambiguous_H_not_used_for_abstention": pool_ambiguous},
        "removal_waterfall": dict(waterfall.most_common()),
        "failing_each_check_after_repair": check_counts(records),
        "failing_each_check_before_repair": check_counts([{"checks": {"failures": f}} for f in before_repair.values()]),
        "failures": failure_summary(records),
        "accepted_by_category": dict(Counter(r["task_category"] for r in passed)),
        "accepted_by_doc": dict(sorted(Counter(r["source"]["doc_id"] for r in passed).items())),
    }
    for s in ("train", "validation", "test"):
        f = out / f"{s}.jsonl"
        if f.exists():
            f.unlink()                       # never leave stale splits from an earlier run
    if enough:
        final = cap_examples(passed + abst_ok, args.max_final, seed=cfg["splits"]["seed"])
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
        for s, rs in splits.items():
            write_jsonl(out / f"{s}.jsonl", rs)
        rep.update({"final": sum(len(v) for v in splits.values()), "removed_cross_split_near_duplicates": removed_overlap,
                    "final_categories": dict(Counter(r["task_category"] for v in splits.values() for r in v)),
                    "splits": split_stats(splits), "split_overlap": overlap})
    else:
        sp = cfg["splits"]
        preview = split_records([dict(r) for r in passed], sp["validation_docs"], sp["test_docs"])
        rep.update({"final": None, "splits_preview_not_written": {k: len(v) for k, v in preview.items()}})
    rd = resolve(args.report_dir)
    write_json(rd / "dataset_report.json", rep)
    rng = random.Random(7)
    sample = rng.sample(passed, min(args.examples, len(passed)))
    write_md(rd / "dataset_report.md", rep, sample)
    print((rd / "dataset_report.md").read_text())


def write_md(path: Path, rep: dict, sample: list[dict]) -> None:
    L = ["# Dataset build report (scripts/build_dataset.py)", "",
         f"* Teacher candidates generated: **{rep['generated_candidates']}** of {rep['plan_items']} planned",
         f"* Passed all checks before repair: {rep['passed_before_repair']}",
         f"* Instructions repaired (bank/FY prefixed from metadata; responses unchanged): **{rep['repaired_instruction']}**"
         f" — of these, {rep['repaired_and_then_passed_all_checks']} passed ALL checks on re-validation",
         f"* Passed after repair, before de-duplication: {rep['passed_after_repair_before_dedup']}",
         f"* Duplicates removed: {rep['duplicates_removed']}",
         f"* **Teacher examples accepted (auto-checked): {rep['teacher_records_auto_checked']}** "
         f"(minimum {rep['min_final']}: {'met' if rep['teacher_target_met'] else 'NOT met'})",
         f"* Derived abstention examples: {rep['abstention_auto_checked']} auto-checked of {rep['abstention_derived']}",
         f"* Excluded by owner decision (configs/exclusions.yaml): {len(rep['owner_exclusions'])}",
         f"* Rupee-glyph normalisation ({rep['glyph_normalisation']['rule']}, 'H' -> '₹'): "
         f"{rep['glyph_normalisation']['candidates_normalised']} candidates normalised "
         f"({rep['glyph_normalisation']['accepted_normalised']} of them accepted), "
         f"{rep['glyph_normalisation']['candidates_excluded_ambiguous']} excluded as ambiguous; banks using 'H' for ₹: "
         f"{', '.join(rep['glyph_normalisation']['banks_using_H_for_rupee'])}"]
    if rep.get("final") is not None:
        L += [f"* **Final dataset: {rep['final']}** — " + ", ".join(
            f"{k} {v['n']} ({', '.join(v['docs'])})" for k, v in rep["splits"].items()),
              f"* Cross-split overlap clean: {rep['split_overlap']['clean']}; removed cross-split near-duplicates: "
              f"{len(rep['removed_cross_split_near_duplicates'])}"]
    else:
        L += [f"* Splits NOT written (too few examples); preview: {rep['splits_preview_not_written']}"]
    L += ["", "## Removal waterfall (each rejected item counted once, at the first check it fails, in this order)", "",
          "| Check | Items removed |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in rep["removal_waterfall"].items()]
    L += ["", "## Items failing each check (non-exclusive)", "", "| Check | Before repair | After repair |", "|---|---|---|"]
    for k in rep["failing_each_check_after_repair"]:
        L.append(f"| {k} | {rep['failing_each_check_before_repair'][k]} | {rep['failing_each_check_after_repair'][k]} |")
    L += ["", "## Pass rate by category (after repair, before de-duplication)", "",
          "| Category | Candidates | Passed |", "|---|---|---|"]
    L += [f"| {c} | {v.get('_total', 0)} | {v.get('_passed', 0)} |" for c, v in rep["failures"]["by_category"].items()]
    L += ["", "Random accepted examples: `results/dataset/accepted_examples_sample.md` (generated dataset content, "
              "git-ignored)."]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n")
    L = [f"# {len(sample)} random accepted examples (seed 7) — generated data, NOT committed", ""]
    for r in sample:
        s = r["source"]
        L += [f"**{r['id']}** — {r['task_category']} — {s['company']} {s['fy_label']}, PDF pp. {s['page_start']}-"
              f"{s['page_end']}" + (" — *instruction repaired*" if r.get("repaired_fields") else ""), "",
              f"> **Q:** {r['instruction']}", ">",
              "> **A:** " + response_body(r["response"]).replace("\n", "\n> "), "", ]
    (path.parent / "accepted_examples_sample.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
