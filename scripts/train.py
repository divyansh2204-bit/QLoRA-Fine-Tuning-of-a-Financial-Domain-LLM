#!/usr/bin/env python
"""QLoRA training (GPU) or local smoke training (CPU, tiny random model). Resumes from the last checkpoint.

    # Colab T4
    python scripts/train.py --config configs/qlora_t4.yaml --train data/dataset/train.jsonl \
        --val data/dataset/validation.jsonl --out outputs/training
    # local smoke test (no download of model weights)
    .venv/bin/python scripts/train.py --config configs/smoke_cpu.yaml --train data/demo/demo_dataset.json \
        --val data/demo/demo_dataset.json --out results/smoke/training
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import _bootstrap  # noqa: F401

from finllm.io_utils import load_yaml, read_jsonl, write_json
from finllm.tokenization import tokenize_records
from finllm.training import attach_lora, train, validate_train_config


def load_records(path: str) -> list[dict]:
    if path.endswith(".json"):
        d = json.loads(Path(path).read_text())
        return d["examples"] if isinstance(d, dict) else d
    return read_jsonl(path)


def build_tiny_model(tokenizer, tiny: dict):
    """Randomly initialised Qwen2-architecture model (a few M params): exercises the code, learns nothing."""
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=len(tokenizer), max_position_embeddings=4096, tie_word_embeddings=True,
                      pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id, **tiny)
    return Qwen2ForCausalLM(cfg)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()
    cfg = validate_train_config(load_yaml(args.config))
    m = cfg["model"]
    from finllm.inference import load_model, load_tokenizer
    tok = load_tokenizer(m.get("tokenizer", m["name"]), m.get("revision"), padding_side="right")
    train_recs = [r for r in load_records(args.train) if r.get("verification_status") == "auto-checked"]
    val_recs = [r for r in load_records(args.val) if r.get("verification_status") == "auto-checked"] if args.val else []
    if not train_recs:
        sys.exit("no auto-checked training records")
    if {r["id"] for r in train_recs} & {r["id"] for r in val_recs} and "smoke" not in args.config:
        sys.exit("train and validation share record ids: refusing to train")
    max_len = int(cfg["training"]["max_seq_length"])
    tr_feats, tr_rep = tokenize_records(tok, train_recs, max_len)
    va_feats, va_rep = tokenize_records(tok, val_recs, max_len) if val_recs else ([], None)
    print("tokenisation (train):", json.dumps({k: v for k, v in tr_rep.to_dict().items() if k != "dropped_too_long"}))
    if tr_rep.dropped_too_long:
        print(f"WARNING: dropped {len(tr_rep.dropped_too_long)} over-long training conversations (not truncated)")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if m["name"] == "tiny-random-qwen2":
        model = build_tiny_model(tok, m["tiny"])
    else:
        model = load_model(m["name"], m.get("revision"), quantization=cfg.get("quantization"))
    model, params = attach_lora(model, cfg)
    print(f"trainable parameters: {params['trainable_params']:,} "
          f"({100 * params['trainable_fraction']:.3f}% of parameters as stored)")
    write_json(out / "run_config.json", {"config": cfg, "config_file": args.config, "train_file": args.train,
                                         "val_file": args.val, "tokenisation_train": tr_rep.to_dict(),
                                         "tokenisation_val": va_rep.to_dict() if va_rep else None,
                                         "parameters": params})
    train(model, tok, cfg, tr_feats, va_feats, out, resume=not args.no_resume)


if __name__ == "__main__":
    main()
