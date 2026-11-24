#!/usr/bin/env python
"""Loss curves from a training log (train_log.jsonl or log_history.json)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401

from finllm.io_utils import read_jsonl
from finllm.plots import plot_loss


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="QLoRA fine-tuning of Qwen2.5-1.5B-Instruct")
    a = ap.parse_args()
    hist = json.loads(Path(a.log).read_text()) if a.log.endswith(".json") else read_jsonl(a.log)
    print(plot_loss(hist, a.out, a.title))


if __name__ == "__main__":
    main()
