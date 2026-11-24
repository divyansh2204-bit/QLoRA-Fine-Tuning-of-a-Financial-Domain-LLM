#!/usr/bin/env python
"""PHASE A: package everything notebook 01 needs into colab_inputs/generation_inputs.zip."""
from __future__ import annotations

import json
import time
from pathlib import Path

import _bootstrap  # noqa: F401

from finllm.io_utils import read_jsonl, sha256_file, write_json, zip_paths
from finllm.paths import PROJECT_ROOT as R


def main() -> None:
    plan = R / "data/generation/generation_plan.jsonl"
    rows = read_jsonl(plan)
    manifest = {"bundle": "generation_inputs", "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "plan_items": len(rows), "plan_sha256": sha256_file(plan),
                "contents": ["src/finllm", "scripts/generate_dataset.py", "scripts/_bootstrap.py",
                             "configs/generation.yaml", "requirements-colab.txt",
                             "data/generation/generation_plan.jsonl", "data/source/leakage_report.json"],
                "note": "Source chunks were filtered for benchmark leakage BEFORE generation "
                        "(see data/source/leakage_report.json)."}
    mpath = R / "data/generation/MANIFEST.json"
    write_json(mpath, manifest)
    entries = {c: R / c for c in manifest["contents"]}
    entries["MANIFEST.json"] = mpath
    z = zip_paths(R / "colab_inputs/generation_inputs.zip", entries)
    print(json.dumps(manifest, indent=1))
    print(f"wrote {z} ({z.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
