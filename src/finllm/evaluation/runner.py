"""Build evaluation items, run any AnswerSystem with resume, and score the results."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

from ..io_utils import append_jsonl, iter_jsonl
from ..schema import context_header
from .metrics import score_benchmark_answer, score_internal_answer
from .systems import AnswerSystem, EvalItem


def benchmark_items(questions: list[dict[str, Any]], mode: str,
                    rag_contexts: dict[str, list[dict[str, Any]]] | None = None) -> list[EvalItem]:
    items = []
    for q in questions:
        ctx: list[dict[str, str]] = []
        if mode == "rag_context":
            ctx = [{"header": c["header"], "text": c["text"]} for c in (rag_contexts or {}).get(q["id"], [])]
        items.append(EvalItem(f"{q['id']}__{mode}", q["question"], ctx, mode, {"qid": q["id"]}))
    return items


def internal_items(records: list[dict[str, Any]]) -> list[EvalItem]:
    return [EvalItem(f"{r['id']}__internal_test", r["instruction"],
                     [{"header": context_header(r["source"]), "text": r["context"]}], "internal_test",
                     {"record_id": r["id"]}) for r in records]


def run_system(system: AnswerSystem, items: list[EvalItem], out_path: str | Path, *, batch_size: int = 4,
               log: Callable[[str], None] = print) -> list[dict[str, Any]]:
    """Answer all items not yet in out_path (resume), appending after each batch. Returns all rows."""
    out_path = Path(out_path)
    done = {r["item_id"] for r in iter_jsonl(out_path) if r.get("status") == "ok"} if out_path.exists() else set()
    todo = [i for i in items if i.item_id not in done]
    # long prompts together -> less padding
    todo.sort(key=lambda i: sum(len(c["text"]) for c in i.contexts))
    log(f"[{system.name}] {len(items)} items, {len(done)} done, {len(todo)} to run")
    for k in range(0, len(todo), batch_size):
        batch = todo[k:k + batch_size]
        ans = system.answer_batch(batch)
        append_jsonl(out_path, [a.to_dict() | {"question": i.question, "meta": i.meta} for i, a in zip(batch, ans)])
        log(f"[{system.name}] {min(k + batch_size, len(todo))}/{len(todo)}")
    # last row per item wins (a retried item may appear twice)
    rows: dict[str, dict[str, Any]] = {}
    for r in iter_jsonl(out_path):
        rows[r["item_id"]] = r
    return [rows[i.item_id] for i in items if i.item_id in rows]


def score_benchmark_rows(rows: list[dict[str, Any]], questions: list[dict[str, Any]], *,
                         rag_contexts: dict[str, list[dict[str, Any]]] | None = None,
                         gold_texts: dict[str, list[str]] | None = None) -> list[dict[str, Any]]:
    qs = {q["id"]: q for q in questions}
    out = []
    for r in rows:
        qid = r["meta"]["qid"]
        ctx = [c["text"] for c in (rag_contexts or {}).get(qid, [])] if r["mode"] in ("rag_context",
                                                                                     "rag_own_retrieval") else []
        s = score_benchmark_answer(qs[qid], r["answer"], contexts=ctx, gold_texts=(gold_texts or {}).get(qid),
                                   truncated=r.get("truncated", False))
        out.append({"system": r["system"], "mode": r["mode"], "status": r["status"], "latency_s": r.get("latency_s"),
                    **s})
    return out


def score_internal_rows(rows: list[dict[str, Any]], records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    recs = {r["id"]: r for r in records}
    return [{"system": r["system"], "mode": r["mode"], "status": r["status"], "latency_s": r.get("latency_s"),
             **score_internal_answer(recs[r["meta"]["record_id"]], r["answer"], r.get("truncated", False))}
            for r in rows]


def gold_texts_by_question(questions: list[dict[str, Any]], gold_pages: list[dict[str, Any]]) -> dict[str, list[str]]:
    pages = {(p["doc_id"], int(p["page"])): p["text"] for p in gold_pages}
    out: dict[str, list[str]] = defaultdict(list)
    for q in questions:
        for ev in q.get("gold_evidence", []):
            t = pages.get((ev["doc_id"], int(ev["page"])))
            if t:
                out[q["id"]].append(t)
    return dict(out)
