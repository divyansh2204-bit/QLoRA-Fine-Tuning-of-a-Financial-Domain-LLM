#!/usr/bin/env python
"""Select candidate chunks and assign a task category to each -> data/generation/generation_plan.jsonl."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finllm.io_utils import load_yaml, read_jsonl, write_json, write_jsonl  # noqa: E402
from finllm.paths import resolve  # noqa: E402
from finllm.source_import import build_generation_plan  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    args = ap.parse_args()
    cfg = load_yaml(resolve(args.config))
    out = {k: resolve(v) for k, v in cfg["outputs"].items()}
    eligible = read_jsonl(out["eligible_chunks"])
    sel = cfg["selection"]
    plan, stats = build_generation_plan(eligible, sel["quotas"], seed=sel["seed"], min_chunk_gap=sel["min_chunk_gap"])
    write_jsonl(out["generation_plan"], plan)
    write_json(out["generation_plan_stats"], stats)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
