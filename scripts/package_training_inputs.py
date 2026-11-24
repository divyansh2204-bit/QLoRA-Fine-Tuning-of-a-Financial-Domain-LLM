#!/usr/bin/env python
"""PHASE C: package everything notebook 02 needs into colab_inputs/training_inputs.zip."""
from __future__ import annotations

import json
import time

import _bootstrap  # noqa: F401

from finllm.io_utils import read_jsonl, sha256_file, write_json, zip_paths
from finllm.paths import PROJECT_ROOT as R

CONTENTS = ["src/finllm", "scripts/train.py", "scripts/_bootstrap.py", "scripts/make_plots.py",
            "evaluation/evaluate.py", "evaluation/score.py", "evaluation/compare.py", "evaluation/_bootstrap.py",
            "configs/qlora_t4.yaml", "configs/eval.yaml", "requirements-colab.txt",
            "data/dataset/train.jsonl", "data/dataset/validation.jsonl", "data/dataset/test.jsonl",
            "data/benchmark/questions.json", "data/rag/benchmark_rag_contexts.jsonl", "data/source/gold_pages.jsonl",
            "results/dataset/dataset_report.json"]


def main() -> None:
    missing = [c for c in CONTENTS if not (R / c).exists()]
    if missing:
        raise SystemExit(f"missing inputs (run scripts/build_dataset.py first): {missing}")
    counts = {s: len(read_jsonl(R / f"data/dataset/{s}.jsonl")) for s in ("train", "validation", "test")}
    ids = {s: {r["id"] for r in read_jsonl(R / f"data/dataset/{s}.jsonl")} for s in counts}
    if ids["train"] & (ids["validation"] | ids["test"]) or ids["validation"] & ids["test"]:
        raise SystemExit("record ids shared between splits: refusing to package")
    manifest = {"bundle": "training_inputs", "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "counts": counts,
                "sha256": {c: sha256_file(R / c) for c in CONTENTS if (R / c).is_file()}, "contents": CONTENTS}
    mpath = R / "data/dataset/MANIFEST.json"
    write_json(mpath, manifest)
    entries = {c: R / c for c in CONTENTS}
    entries["MANIFEST.json"] = mpath
    z = zip_paths(R / "colab_inputs/training_inputs.zip", entries)
    print(json.dumps(counts))
    print(f"wrote {z} ({z.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
