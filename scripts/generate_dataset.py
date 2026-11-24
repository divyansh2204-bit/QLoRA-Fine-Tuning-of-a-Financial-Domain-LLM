#!/usr/bin/env python
"""Teacher generation of instruction-response candidates (GPU; run by notebook 01). Resumable.

    python scripts/generate_dataset.py --plan data/generation/generation_plan.jsonl \
        --config configs/generation.yaml --out-dir outputs/generation [--limit 16]

Each finished batch is appended (and fsync'ed) to <out-dir>/raw_generations.jsonl; on restart, items already in
that file are skipped. KNOWLEDGE DISTILLATION: outputs are written by the teacher model (see finllm.generation).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import _bootstrap  # noqa: F401

from finllm.generation import run_generation
from finllm.inference import GenerationSettings, generate_batch, load_model, load_tokenizer
from finllm.io_utils import load_yaml, read_jsonl, write_json
from finllm.prompts import PROMPT_VERSION, TEACHER_PROMPTS


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--config", default="configs/generation.yaml")
    ap.add_argument("--out-dir", default="outputs/generation")
    ap.add_argument("--limit", type=int, default=None, help="only generate N more items (quick test)")
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    plan = read_jsonl(args.plan)
    t = cfg["teacher"]
    from finllm.colab import env_metadata, require_gpu
    gpu = require_gpu()
    t0 = time.time()
    tok = load_tokenizer(t["name"], t.get("revision"), padding_side="left")
    model = load_model(t["name"], t.get("revision"), quantization=cfg["quantization"])
    print(f"teacher loaded in {time.time() - t0:.0f}s; GPU memory {__import__('torch').cuda.memory_allocated()/1e9:.1f} GB")
    g = cfg["generation"]
    settings = GenerationSettings(max_new_tokens=int(g.get("default_max_new_tokens", 256)),
                                  do_sample=bool(g.get("do_sample", False)),
                                  repetition_penalty=float(g.get("repetition_penalty", 1.0)),
                                  batch_size=int(g.get("batch_size", 8)))

    def gen_fn(msgs, max_new_tokens):
        settings.max_new_tokens = max_new_tokens
        return generate_batch(model, tok, msgs, settings)

    teacher_meta = {"model": t["name"], "revision": t.get("revision"), "quantization": "4-bit nf4"}
    stats = run_generation(plan, out / "raw_generations.jsonl", gen_fn, gen_cfg=g, teacher_meta=teacher_meta,
                           limit=args.limit)
    meta_path = out / "run_metadata.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"sessions": []}
    versions = sorted({p.get("prompt_version") or PROMPT_VERSION for p in plan})
    meta.update({"teacher": teacher_meta, "generation_config": g, "prompt_versions": versions,
                 "teacher_prompts": {v: {"system": TEACHER_PROMPTS[v][0], "tasks": TEACHER_PROMPTS[v][1]}
                                     for v in versions},
                 "plan_items": len(plan), "plan_file": str(args.plan)})
    meta["sessions"].append({"gpu": gpu, "env": env_metadata(), **stats})
    rows = read_jsonl(out / "raw_generations.jsonl")
    meta["total_generated"] = len({r["id"] for r in rows})
    meta["parse_errors"] = sum(1 for r in rows if r.get("parse_error"))
    meta["truncated"] = sum(1 for r in rows if r.get("truncated"))
    write_json(meta_path, meta)
    print(json.dumps({k: meta[k] for k in ("plan_items", "total_generated", "parse_errors", "truncated")}))


if __name__ == "__main__":
    main()
