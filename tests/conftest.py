import copy
import json
import os
from pathlib import Path

import pytest

os.environ.setdefault("HF_HUB_OFFLINE", "1")          # tests never download anything
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parents[1]
STUDENT = "Qwen/Qwen2.5-1.5B-Instruct"
STUDENT_REV = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"


@pytest.fixture(scope="session")
def root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def demo_records():
    d = json.loads((ROOT / "data/demo/demo_dataset.json").read_text())
    return d["examples"]


@pytest.fixture
def demo(demo_records):
    return copy.deepcopy(demo_records)


@pytest.fixture(scope="session")
def qwen_tokenizer():
    """The real Qwen2.5 tokenizer from the local HF cache (a few MB; fetched once during setup)."""
    try:
        from finllm.inference import load_tokenizer
        return load_tokenizer(STUDENT, STUDENT_REV, padding_side="right")
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"Qwen2.5 tokenizer not in the local HF cache ({e}); run docs/TRAINING_GUIDE.md setup")


def make_question(qid="Q01", doc="sbi_fy2026", page=18, quote="net profit grew by 12.88% to ₹80,032 crore",
                  nums=(("80,032",),), answerable=True, strings=None):
    q = {"id": qid, "question": "What was SBI's standalone net profit for FY2025-26?", "question_type": "direct",
         "answerable": answerable, "expected_answer": "₹80,032 crore, up 12.88%.",
         "required_numbers": [list(n) for n in nums], "required_units": ["crore"],
         "gold_evidence": [{"doc_id": doc, "page": page, "evidence_quote": quote, "anchor": "80,032"}]
         if answerable else []}
    if strings:
        q["required_strings"] = strings
    return q
