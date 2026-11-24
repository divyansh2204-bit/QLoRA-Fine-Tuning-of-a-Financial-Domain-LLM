#!/usr/bin/env python
"""Package everything notebook 01 needs into ONE zip.

    .venv/bin/python scripts/package_generation_inputs.py                       # round 1 -> generation_inputs.zip
    .venv/bin/python scripts/package_generation_inputs.py --mode regeneration   # round 2 -> regeneration_inputs.zip
"""
from __future__ import annotations

import argparse
import json
import time

import _bootstrap  # noqa: F401

from finllm.io_utils import read_jsonl, sha256_file, write_json, zip_paths
from finllm.paths import PROJECT_ROOT as R

MODES = {
    "generation": {"plan": "data/generation/generation_plan.jsonl", "zip": "colab_inputs/generation_inputs.zip",
                   "output_prefix": "generation_outputs", "outputs_dir": "outputs/generation"},
    "regeneration": {"plan": "data/generation/regeneration_plan_v2.jsonl",
                     "zip": "colab_inputs/regeneration_inputs.zip",
                     "output_prefix": "regeneration_outputs", "outputs_dir": "outputs/regeneration"},
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=list(MODES), default="generation")
    a = ap.parse_args()
    m = MODES[a.mode]
    plan = R / m["plan"]
    rows = read_jsonl(plan)
    versions = sorted({r.get("prompt_version") or "gen-v1" for r in rows})
    manifest = {"bundle": f"{a.mode}_inputs", "mode": a.mode, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "plan_file": m["plan"], "plan_items": len(rows), "plan_sha256": sha256_file(plan),
                "prompt_versions": versions, "output_prefix": m["output_prefix"], "outputs_dir": m["outputs_dir"],
                "contents": ["src/finllm", "scripts/generate_dataset.py", "scripts/_bootstrap.py",
                             "configs/generation.yaml", "requirements-colab.txt", m["plan"],
                             "data/source/leakage_report.json"],
                "note": "Source chunks were filtered for benchmark leakage BEFORE generation "
                        "(see data/source/leakage_report.json)."}
    mpath = R / f"data/generation/MANIFEST_{a.mode}.json"
    write_json(mpath, manifest)
    entries = {c: R / c for c in manifest["contents"]}
    entries["MANIFEST.json"] = mpath
    z = zip_paths(R / m["zip"], entries)
    print(json.dumps({k: v for k, v in manifest.items() if k != "contents"}, indent=1))
    print(f"wrote {z} ({z.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
