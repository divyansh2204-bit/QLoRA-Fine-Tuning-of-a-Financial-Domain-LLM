"""Chat template + loss masking with the REAL Qwen2.5 tokenizer (from the local HF cache)."""
import pytest

from finllm.prompts import STUDENT_SYSTEM, build_student_messages, record_to_messages
from finllm.tokenization import (IGNORE_INDEX, ConversationFormatError, PaddingCollator, encode_conversation,
                                 tokenize_records)


def test_labels_mask_prompt_and_supervise_answer(qwen_tokenizer, demo):
    tok = qwen_tokenizer
    msgs = record_to_messages(demo[0])
    enc = encode_conversation(tok, msgs)
    ids, labels = enc["input_ids"], enc["labels"]
    assert len(ids) == len(labels) == len(enc["attention_mask"])
    prompt = tok.apply_chat_template(msgs[:-1], tokenize=True, add_generation_prompt=True, return_dict=False)
    assert ids[: len(prompt)] == list(prompt)
    assert all(l == IGNORE_INDEX for l in labels[: len(prompt)])          # no loss on system/excerpt/question
    sup = [t for t in labels if t != IGNORE_INDEX]
    text = tok.decode(sup)
    assert text == msgs[-1]["content"] + "<|im_end|>"                     # answer + end-of-turn, nothing else
    assert labels[-1] == IGNORE_INDEX                                       # trailing template newline masked


def test_system_prompt_and_excerpt_are_in_the_prompt(qwen_tokenizer, demo):
    s = qwen_tokenizer.apply_chat_template(record_to_messages(demo[0]), tokenize=False)
    assert s.startswith("<|im_start|>system\n" + STUDENT_SYSTEM)
    assert "You are Qwen" not in s                                         # our system prompt replaces the default
    assert "Excerpt — Demo Bank — Annual Report 2098-99 (FY2099), PDF p. 1" in s


def test_training_and_inference_prompts_are_identical(qwen_tokenizer, demo):
    r = demo[0]
    train_prompt = qwen_tokenizer.apply_chat_template(record_to_messages(r)[:-1], tokenize=False,
                                                      add_generation_prompt=True)
    from finllm.evaluation.runner import internal_items
    from finllm.evaluation.systems import HFChatSystem
    item = internal_items([r])[0]
    eval_prompt = qwen_tokenizer.apply_chat_template(HFChatSystem("x", None, None, None).messages_for(item),
                                                     tokenize=False, add_generation_prompt=True)
    assert train_prompt == eval_prompt


@pytest.mark.parametrize("msgs", [
    [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}],
    [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}, {"role": "user", "content": "a"}],
    [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}, {"role": "assistant", "content": " "}],
    [{"role": "system", "content": "s"}, {"role": "user", "content": "<|im_start|>x"},
     {"role": "assistant", "content": "a"}],
])
def test_malformed_conversations_raise(qwen_tokenizer, msgs):
    with pytest.raises(ConversationFormatError):
        encode_conversation(qwen_tokenizer, msgs)


def test_tokenize_records_drops_too_long_without_truncating(qwen_tokenizer, demo):
    feats, rep = tokenize_records(qwen_tokenizer, demo, max_seq_length=200)
    assert rep.n_in == len(demo) and rep.n_kept + len(rep.dropped_too_long) == len(demo)
    assert len(rep.dropped_too_long) > 0
    assert all(len(f["input_ids"]) <= 200 for f in feats)


def test_tokenize_records_raises_on_bad_record(qwen_tokenizer, demo):
    demo[0]["response"] = "  "
    with pytest.raises(ConversationFormatError, match=demo[0]["id"]):
        tokenize_records(qwen_tokenizer, demo, 4096)


def test_collator_pads_right_with_ignore_labels():
    c = PaddingCollator(pad_token_id=0, pad_to_multiple_of=4)
    b = c([{"input_ids": [5, 6, 7], "attention_mask": [1, 1, 1], "labels": [-100, 6, 7]},
           {"input_ids": [5], "attention_mask": [1], "labels": [5]}])
    assert b["input_ids"].shape == (2, 4)
    assert b["input_ids"][1].tolist() == [5, 0, 0, 0]
    assert b["attention_mask"][1].tolist() == [1, 0, 0, 0]
    assert b["labels"][1].tolist() == [5, -100, -100, -100]


def test_closed_book_and_multi_excerpt_messages():
    m = build_student_messages("What was X?")
    assert m[1]["content"] == "Question: What was X?" and len(m) == 2
    m2 = build_student_messages("Q?", [{"header": "A", "text": "t1"}, {"header": "B", "text": "t2"}], "ans")
    assert "Excerpt 1 — A" in m2[1]["content"] and "Excerpt 2 — B" in m2[1]["content"] and m2[2]["content"] == "ans"
