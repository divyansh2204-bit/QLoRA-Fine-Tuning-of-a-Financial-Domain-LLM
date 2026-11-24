#!/usr/bin/env python
"""PHASE C (fewer than 300 passed): plan a regeneration round for the FAILED teacher items only.

Each failed item keeps its id, excerpt, task category and term; it is regenerated with the improved prompt
(`gen-v2`, finllm.prompts.TEACHER_SYSTEM_V2). Accepted items are not regenerated. When the regenerated outputs come
back, `scripts/build_dataset.py --generation-zip <round1.zip> <round2.zip>` uses the round-2 attempt for these ids
(later file wins) and re-runs every check on every item. Checks are unchanged.

    .venv/bin/python scripts/build_regeneration_plan.py
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

import _bootstrap  # noqa: F401

from finllm.io_utils import load_yaml, read_jsonl, write_json, write_jsonl
from finllm.paths import resolve
from finllm.prompts import PROMPT_VERSION_V2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--candidates", default="data/dataset/all_candidates.jsonl")
    ap.add_argument("--out", default="data/generation/regeneration_plan_v2.jsonl")
    args = ap.parse_args()
    cfg = load_yaml(resolve(args.config))
    plan = {p["id"]: p for p in read_jsonl(resolve(cfg["outputs"]["generation_plan"]))}
    cands = [r for r in read_jsonl(resolve(args.candidates)) if r["task_category"] != "abstention"]
    failed = [r for r in cands if r["verification_status"] != "auto-checked"]
    rows = []
    for r in sorted(failed, key=lambda r: r["id"]):
        item = dict(plan[r["id"]])
        item["prompt_version"] = PROMPT_VERSION_V2
        item["regeneration_round"] = 2
        item["previous_failures"] = sorted({f.split(":")[0] if f.startswith(("parse", "missing_fields", "duplicate_of"))
                                            else f for f in r["checks"]["failures"]})
        rows.append(item)
    write_jsonl(resolve(args.out), rows)
    reasons = Counter(f for r in rows for f in r["previous_failures"])
    stats = {"n_items": len(rows), "accepted_not_regenerated": len(cands) - len(failed),
             "per_category": dict(Counter(r["task_category"] for r in rows)),
             "per_doc": dict(sorted(Counter(r["doc_id"] for r in rows).items())),
             "previous_failure_reasons": dict(reasons.most_common()), "prompt_version": PROMPT_VERSION_V2}
    write_json(resolve("data/generation/regeneration_plan_v2_stats.json"), stats)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
