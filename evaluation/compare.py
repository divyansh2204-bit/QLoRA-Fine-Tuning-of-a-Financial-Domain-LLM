#!/usr/bin/env python
"""Command-line comparison of responses: base model vs fine-tuned model (vs saved RAG answer).

    # Colab / any CUDA machine (4-bit):
    python evaluation/compare.py --adapter outputs/training/adapter \
        --question "What was Axis Bank's net interest margin in FY2025-26?"
    # with an excerpt file as context
    python evaluation/compare.py --adapter ... --question "..." --context-file excerpt.txt
    # benchmark question id: also shows the saved RAG answer
    python evaluation/compare.py --adapter ... --qid Q10
    # offline view of already generated answers (no model needed, works on the Mac):
    .venv/bin/python evaluation/compare.py --from-eval-dir results/colab/training/<run>/eval --qid Q10
"""
from __future__ import annotations

import argparse
import textwrap
from pathlib import Path

import _bootstrap  # noqa: F401

from finllm.io_utils import iter_jsonl, load_yaml, read_jsonl
from finllm.source_import import load_benchmark


def show(title: str, text: str) -> None:
    print(f"\n=== {title} " + "=" * max(0, 66 - len(title)))
    print(textwrap.fill(text or "(empty)", 100, replace_whitespace=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--question")
    ap.add_argument("--qid")
    ap.add_argument("--context-file")
    ap.add_argument("--adapter")
    ap.add_argument("--model-config", default="configs/qlora_t4.yaml")
    ap.add_argument("--eval-config", default="configs/eval.yaml")
    ap.add_argument("--benchmark", default="data/benchmark/questions.json")
    ap.add_argument("--rag", default="data/rag/rag_outputs.jsonl")
    ap.add_argument("--from-eval-dir")
    args = ap.parse_args()
    q = None
    if args.qid:
        q = next(x for x in load_benchmark(args.benchmark) if x["id"] == args.qid)
        args.question = q["question"]
    if not args.question:
        raise SystemExit("--question or --qid required")
    print(f"QUESTION: {args.question}")
    if q:
        show("reference (NEEDS HUMAN VERIFICATION)", q["expected_answer"])
    if args.from_eval_dir:
        for f in sorted(Path(args.from_eval_dir).glob("*/benchmark_*.jsonl")):
            for r in iter_jsonl(f):
                if r["meta"].get("qid") == args.qid:
                    show(f"{r['system']} [{r['mode']}]", r["answer"])
    else:
        from finllm.evaluation.systems import EvalItem, HFChatSystem
        from finllm.inference import GenerationSettings, load_model, load_tokenizer
        mc, ec = load_yaml(args.model_config), load_yaml(args.eval_config)
        m, g = mc["model"], ec["generation"]
        ctx = [{"header": "user-provided excerpt", "text": Path(args.context_file).read_text()}] \
            if args.context_file else []
        item = EvalItem("cli", args.question, ctx, "rag_context" if ctx else "closed_book")
        tok = load_tokenizer(m["name"], m.get("revision"))
        st = GenerationSettings(int(g["max_new_tokens"]), False, float(g["repetition_penalty"]), 1)
        base = load_model(m["name"], m.get("revision"), quantization=mc.get("quantization"))
        show("base model", HFChatSystem("base", base, tok, st).answer_batch([item])[0].answer)
        if args.adapter:
            from peft import PeftModel
            ft = PeftModel.from_pretrained(base, args.adapter).eval()
            show("fine-tuned (QLoRA adapter)", HFChatSystem("ft", ft, tok, st).answer_batch([item])[0].answer)
    if q and Path(args.rag).exists():
        r = {x["qid"]: x for x in read_jsonl(args.rag)}.get(q["id"])
        if r:
            show("RAG (qwen2.5:7b, saved output)", r["answer"])


if __name__ == "__main__":
    main()
