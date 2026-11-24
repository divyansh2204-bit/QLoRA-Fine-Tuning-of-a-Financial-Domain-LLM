#!/usr/bin/env python
"""Generate answers of the base or fine-tuned model on the evaluation sets (resumable JSONL per set).

    # Colab (4-bit base model, optionally + LoRA adapter)
    python evaluation/evaluate.py --system base      --out-dir outputs/eval
    python evaluation/evaluate.py --system finetuned --adapter outputs/training/adapter --out-dir outputs/eval
    # local smoke run (CPU; tiny random model or a small real model, no quantisation)
    .venv/bin/python evaluation/evaluate.py --system base --model-config configs/smoke_cpu.yaml --limit 2 ...

Sets (configs/eval.yaml): benchmark_closed_book, benchmark_rag_context, internal_test. Scoring is separate
(evaluation/score.py), so answers are never re-generated to change a metric.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import _bootstrap  # noqa: F401

from finllm.evaluation.runner import benchmark_items, internal_items, run_system
from finllm.evaluation.systems import HFChatSystem
from finllm.inference import GenerationSettings, load_model, load_tokenizer
from finllm.io_utils import load_yaml, read_jsonl, write_json
from finllm.source_import import load_benchmark


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=["base", "finetuned"], required=True)
    ap.add_argument("--model-config", default="configs/qlora_t4.yaml")
    ap.add_argument("--eval-config", default="configs/eval.yaml")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--model-name", default=None, help="override model name (e.g. a small model for CPU smoke)")
    ap.add_argument("--benchmark", default="data/benchmark/questions.json")
    ap.add_argument("--rag-contexts", default="data/rag/benchmark_rag_contexts.jsonl")
    ap.add_argument("--test", default="data/dataset/test.jsonl")
    ap.add_argument("--sets", nargs="*", default=None)
    ap.add_argument("--out-dir", default="outputs/eval")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    if args.system == "finetuned" and not args.adapter:
        raise SystemExit("--adapter is required for --system finetuned")
    mcfg = load_yaml(args.model_config)
    ecfg = load_yaml(args.eval_config)
    m = mcfg["model"]
    name = args.model_name or m["name"]
    tok = load_tokenizer(m.get("tokenizer", name) if name == "tiny-random-qwen2" else name,
                         None if args.model_name else m.get("revision"), padding_side="left")
    t0 = time.time()
    if name == "tiny-random-qwen2":
        model = _tiny(tok, m["tiny"], args.adapter)
    else:
        model = load_model(name, None if args.model_name else m.get("revision"),
                           quantization=mcfg.get("quantization"), adapter_path=args.adapter)
    load_s = time.time() - t0
    g = ecfg["generation"]
    settings = GenerationSettings(max_new_tokens=int(g["max_new_tokens"]), do_sample=bool(g["do_sample"]),
                                  repetition_penalty=float(g["repetition_penalty"]), batch_size=int(g["batch_size"]))
    sysname = f"{args.system}:{name.split('/')[-1]}"
    system = HFChatSystem(sysname, model, tok, settings)
    sets = args.sets or [k for k, v in ecfg["eval_sets"].items() if v]
    questions = load_benchmark(args.benchmark)
    rag_ctx = {r["qid"]: r["contexts"] for r in read_jsonl(args.rag_contexts)} if Path(args.rag_contexts).exists() else {}
    out = Path(args.out_dir) / args.system
    out.mkdir(parents=True, exist_ok=True)
    summary = {"system": sysname, "model": name, "adapter": args.adapter, "load_s": round(load_s, 1),
               "generation": g, "sets": {}}
    for s in sets:
        if s == "benchmark_closed_book":
            items = benchmark_items(questions, "closed_book")
        elif s == "benchmark_rag_context":
            if not rag_ctx:
                print("skipping benchmark_rag_context: no RAG contexts file")
                continue
            items = benchmark_items(questions, "rag_context", rag_ctx)
        elif s == "internal_test":
            if not Path(args.test).exists():
                print(f"skipping internal_test: {args.test} not found")
                continue
            items = internal_items([r for r in read_jsonl(args.test) if r["verification_status"] == "auto-checked"])
        else:
            raise SystemExit(f"unknown set {s}")
        if args.limit:
            items = items[: args.limit]
        t1 = time.time()
        rows = run_system(system, items, out / f"{s}.jsonl", batch_size=settings.batch_size)
        summary["sets"][s] = {"n": len(rows), "wall_s": round(time.time() - t1, 1)}
    write_json(out / "run_summary.json", summary)
    print(json.dumps(summary, indent=1, default=str))


def _tiny(tok, tiny_cfg, adapter):
    import importlib.util
    spec = importlib.util.spec_from_file_location("train_script", Path(_bootstrap.ROOT) / "scripts" / "train.py")
    mod = importlib.util.module_from_spec(spec)
    import sys
    sys.path.insert(0, str(Path(_bootstrap.ROOT) / "scripts"))
    spec.loader.exec_module(mod)
    model = mod.build_tiny_model(tok, tiny_cfg)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    return model.eval()


if __name__ == "__main__":
    main()
