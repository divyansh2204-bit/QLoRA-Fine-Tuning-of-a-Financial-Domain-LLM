"""Cached loading of the recorded files in dashboard/data/ (written by scripts/export_dashboard_data.py)."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

DATA = Path(__file__).resolve().parents[1] / "data"

BASE = "base:Qwen2.5-1.5B-Instruct"
FT = "finetuned:Qwen2.5-1.5B-Instruct"
RAG = "rag_qwen2.5-7b"

# key in benchmark.json -> (system, mode) in the score files, label, model family (decides the colour)
SYSTEMS = {
    "base_closed_book": {"id": (BASE, "closed_book"), "label": "Base 1.5B, closed-book", "family": "base"},
    "finetuned_closed_book": {"id": (FT, "closed_book"), "label": "Fine-tuned 1.5B, closed-book", "family": "ft"},
    "base_rag_context": {"id": (BASE, "rag_context"), "label": "Base 1.5B + RAG's sources", "family": "base"},
    "finetuned_rag_context": {"id": (FT, "rag_context"), "label": "Fine-tuned 1.5B + RAG's sources",
                              "family": "ft"},
    "rag_7b": {"id": (RAG, "rag_own_retrieval"), "label": "RAG system, 7B", "family": "rag"},
}
CATEGORY_LABELS = {
    "direct_retrieval": "Direct retrieval", "comparison": "Comparison",
    "numerical_interpretation": "Numerical interpretation", "unsupported": "Unanswerable",
    "fact_extraction": "Fact extraction", "unit_interpretation": "Unit interpretation", "summary": "Summary",
    "terminology": "Terminology", "abstention": "Abstention",
}


@st.cache_data
def load_json(name: str):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


@st.cache_data
def load_scores(name: str) -> pd.DataFrame:
    """Per-question scores as text ("True" / "False" / "" = not applicable)."""
    return pd.read_csv(DATA / name, dtype=str, keep_default_na=False)


def benchmark_summary() -> dict[str, dict]:
    """summary.json rows keyed like SYSTEMS."""
    rows = load_json("summary.json")["benchmark"]
    return {key: rows[" | ".join(s["id"])] for key, s in SYSTEMS.items()}


def internal_summary() -> dict[str, dict]:
    rows = load_json("summary.json")["internal_test"]
    return {"base": rows[BASE], "finetuned": rows[FT]}


def question_scores(qid: str) -> dict[str, dict]:
    df = load_scores("benchmark_scores.csv")
    rows = {(r["system"], r["mode"]): r for r in df[df["qid"] == qid].to_dict("records")}
    return {key: rows[s["id"]] for key, s in SYSTEMS.items()}


def count(fraction: str) -> int:
    """'14/17' -> 14"""
    return int(fraction.split("/")[0])


def run_date() -> str:
    t = datetime.strptime(load_json("run_metadata.json")["time_utc"], "%Y-%m-%dT%H:%M:%SZ")
    return f"{t.day} {t:%b %Y}"
