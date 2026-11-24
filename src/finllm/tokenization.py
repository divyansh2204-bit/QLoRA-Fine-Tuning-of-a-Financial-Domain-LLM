"""Chat-template tokenisation with assistant-only loss masking.

For each conversation [system, user, assistant]:

    prompt_ids = template(system, user, add_generation_prompt=True)   # "...<|im_start|>assistant\n"
    full_ids   = template(system, user, assistant)                     # prompt_ids + answer + "<|im_end|>\n"

`full_ids` MUST start with `prompt_ids` (otherwise the template renders the prompt differently when an answer
follows it, and masking by length would be wrong) -> ConversationFormatError, never a silent fallback.

labels = -100 for every prompt token (no loss on system prompt, excerpt or question) and for anything after the
final <|im_end|> (the template's trailing newline); the answer tokens and the closing <|im_end|> are learned, so
the model learns to stop. Conversations longer than max_seq_length are DROPPED and reported, never truncated
(truncation would cut off the answer or the excerpt the answer depends on).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

IGNORE_INDEX = -100


class ConversationFormatError(ValueError):
    pass


def validate_messages(messages: list[dict[str, str]]) -> None:
    roles = [m.get("role") for m in messages]
    if roles != ["system", "user", "assistant"]:
        raise ConversationFormatError(f"expected roles [system, user, assistant], got {roles}")
    for m in messages:
        if not isinstance(m.get("content"), str) or not m["content"].strip():
            raise ConversationFormatError(f"empty or non-string content for role {m.get('role')}")
        if "<|im_start|>" in m["content"] or "<|im_end|>" in m["content"]:
            raise ConversationFormatError("message content contains chat-template control tokens")


def _ids(tokenizer, messages, **kw) -> list[int]:
    out = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False, **kw)
    if isinstance(out, dict) or hasattr(out, "keys"):
        out = out["input_ids"]
    return list(out)


def encode_conversation(tokenizer, messages: list[dict[str, str]]) -> dict[str, list[int]]:
    validate_messages(messages)
    prompt_ids = _ids(tokenizer, messages[:-1], add_generation_prompt=True)
    full_ids = _ids(tokenizer, messages)
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise ConversationFormatError("chat template: prompt is not a prefix of prompt+answer")
    labels = [IGNORE_INDEX] * len(prompt_ids) + full_ids[len(prompt_ids):]
    end_id = tokenizer.convert_tokens_to_ids("<|im_end|>") if "<|im_end|>" in tokenizer.get_vocab() \
        else tokenizer.eos_token_id
    last_end = max((i for i, t in enumerate(full_ids) if t == end_id), default=None)
    if last_end is None or last_end < len(prompt_ids):
        raise ConversationFormatError("no end-of-turn token after the assistant answer")
    for i in range(last_end + 1, len(labels)):
        labels[i] = IGNORE_INDEX
    if all(l == IGNORE_INDEX for l in labels):
        raise ConversationFormatError("no supervised tokens")
    return {"input_ids": full_ids, "attention_mask": [1] * len(full_ids), "labels": labels}


@dataclass
class TokenisationReport:
    n_in: int = 0
    n_kept: int = 0
    dropped_too_long: list[str] = field(default_factory=list)
    lengths: list[int] = field(default_factory=list)
    supervised_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        ls = sorted(self.lengths)
        pct = (lambda q: ls[min(len(ls) - 1, int(q * len(ls)))] if ls else None)
        return {"n_in": self.n_in, "n_kept": self.n_kept, "n_dropped_too_long": len(self.dropped_too_long),
                "dropped_too_long": self.dropped_too_long, "max_len": max(ls) if ls else None,
                "p50_len": pct(0.5), "p95_len": pct(0.95), "supervised_tokens": self.supervised_tokens}


def tokenize_records(tokenizer, records: list[dict[str, Any]], max_seq_length: int
                     ) -> tuple[list[dict[str, list[int]]], TokenisationReport]:
    """Encode dataset records (see prompts.record_to_messages). Raises on any malformed conversation."""
    from .prompts import record_to_messages
    rep = TokenisationReport(n_in=len(records))
    feats = []
    for r in records:
        try:
            enc = encode_conversation(tokenizer, record_to_messages(r, with_response=True))
        except ConversationFormatError as e:
            raise ConversationFormatError(f"record {r.get('id')}: {e}") from e
        n = len(enc["input_ids"])
        if n > max_seq_length:
            rep.dropped_too_long.append(r["id"])
            continue
        rep.lengths.append(n)
        rep.supervised_tokens += sum(1 for l in enc["labels"] if l != IGNORE_INDEX)
        feats.append(enc)
    rep.n_kept = len(feats)
    return feats, rep


class PaddingCollator:
    """Right-pads input_ids/attention_mask/labels in a batch (labels padded with -100)."""

    def __init__(self, pad_token_id: int, pad_to_multiple_of: int | None = 8):
        self.pad_token_id = pad_token_id
        self.mult = pad_to_multiple_of

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        n = max(len(f["input_ids"]) for f in features)
        if self.mult:
            n = ((n + self.mult - 1) // self.mult) * self.mult
        ids, att, lab = [], [], []
        for f in features:
            pad = n - len(f["input_ids"])
            ids.append(list(f["input_ids"]) + [self.pad_token_id] * pad)
            att.append(list(f["attention_mask"]) + [0] * pad)
            lab.append(list(f["labels"]) + [IGNORE_INDEX] * pad)
        return {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(att), "labels": torch.tensor(lab)}
