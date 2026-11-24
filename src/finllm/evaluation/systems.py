"""Common interface for the systems being compared: base model, QLoRA fine-tuned model, RAG.

Every system answers a list of :class:`EvalItem` and returns :class:`SystemAnswer` objects, so the same scoring
code is applied to all of them.

* :class:`HFChatSystem`   – a Hugging Face causal LM (+ optional LoRA adapter), greedy decoding; used for the
                            base model and the fine-tuned model with byte-identical prompts.
* :class:`SavedRAGSystem` – reads the RAG project's saved benchmark outputs (no re-generation).
* :class:`LiveRAGSystem`  – calls the RAG project's ``answer()`` in a subprocess with the RAG project's OWN venv
                            (never imported into this environment). Only needed if saved outputs are missing.
* :class:`PendingSystem`  – placeholder that returns status "pending" instead of fabricating outputs.
"""
from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from ..io_utils import read_jsonl
from ..prompts import build_student_messages


@dataclass
class EvalItem:
    item_id: str
    question: str
    contexts: list[dict[str, str]] = field(default_factory=list)  # [{"header", "text"}]; [] = closed-book
    mode: str = "closed_book"            # closed_book | rag_context | internal_test | rag_own_retrieval
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class SystemAnswer:
    item_id: str
    system: str
    mode: str
    answer: str
    status: str = "ok"                    # ok | error | pending
    latency_s: float | None = None
    n_input_tokens: int | None = None
    n_output_tokens: int | None = None
    truncated: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AnswerSystem(Protocol):
    name: str

    def answer_batch(self, items: list[EvalItem]) -> list[SystemAnswer]: ...


class HFChatSystem:
    def __init__(self, name: str, model, tokenizer, settings):
        self.name, self.model, self.tokenizer, self.settings = name, model, tokenizer, settings

    def messages_for(self, item: EvalItem) -> list[dict[str, str]]:
        return build_student_messages(item.question, item.contexts or None)

    def answer_batch(self, items: list[EvalItem]) -> list[SystemAnswer]:
        from ..inference import generate_batch
        res = generate_batch(self.model, self.tokenizer, [self.messages_for(i) for i in items], self.settings)
        return [SystemAnswer(i.item_id, self.name, i.mode, r.text, "ok", round(r.latency_s, 3), r.n_input_tokens,
                             r.n_output_tokens, r.truncated, {"batch_latency_s": round(r.batch_latency_s, 3),
                                                              "batch_size": len(items)})
                for i, r in zip(items, res)]


class SavedRAGSystem:
    """Saved outputs of the RAG project (results/answers/<config>.jsonl, imported to data/rag/)."""

    def __init__(self, path: str | Path, name: str = "rag_qwen2.5-7b"):
        self.name = name
        self.rows = {r["qid"]: r for r in read_jsonl(path)}

    def answer_batch(self, items: list[EvalItem]) -> list[SystemAnswer]:
        out = []
        for it in items:
            r = self.rows.get(it.meta.get("qid", it.item_id))
            if r is None:
                out.append(SystemAnswer(it.item_id, self.name, "rag_own_retrieval", "", "pending"))
                continue
            lat = ((r.get("retrieval_ms") or 0) + (r.get("generation_ms") or 0)) / 1000
            out.append(SystemAnswer(it.item_id, self.name, "rag_own_retrieval", r.get("answer") or "",
                                    "error" if r.get("error") else "ok", round(lat, 3),
                                    (r.get("llm_usage") or {}).get("prompt_tokens"),
                                    (r.get("llm_usage") or {}).get("completion_tokens"), False,
                                    {"citations": r.get("citations"), "rag_config": r.get("config"),
                                     "rag_abstained": r.get("abstained"), "latency_note":
                                     "Ollama on Apple Silicon (owner's Mac), not comparable to T4 latency"}))
        return out


class LiveRAGSystem:
    """Run the RAG project's answer() with ITS OWN interpreter (read-only use of that project)."""

    def __init__(self, rag_dir: str | Path, name: str = "rag_live", timeout_s: int = 900):
        self.rag_dir = Path(rag_dir).expanduser()
        self.python = self.rag_dir / ".venv" / "bin" / "python"
        self.name, self.timeout_s = name, timeout_s

    def answer_batch(self, items: list[EvalItem]) -> list[SystemAnswer]:
        if not self.python.exists():
            return [SystemAnswer(i.item_id, self.name, "rag_own_retrieval", "", "pending",
                                 extra={"reason": f"RAG venv not found: {self.python}"}) for i in items]
        code = ("import json,sys,time\nfrom bankrag.pipeline import answer\n"
                "for line in sys.stdin:\n q=json.loads(line); t=time.time(); r=answer(q['question'])\n"
                " print(json.dumps({'id':q['id'],'answer':r['answer'],'latency_s':time.time()-t,"
                "'citations':r.get('citations')}), flush=True)\n")
        payload = "\n".join(json.dumps({"id": i.item_id, "question": i.question}) for i in items) + "\n"
        try:
            proc = subprocess.run([str(self.python), "-c", code], input=payload, capture_output=True, text=True,
                                  cwd=self.rag_dir, timeout=self.timeout_s * max(1, len(items)))
        except subprocess.TimeoutExpired:
            return [SystemAnswer(i.item_id, self.name, "rag_own_retrieval", "", "error",
                                 extra={"reason": "timeout"}) for i in items]
        got = {}
        for line in proc.stdout.splitlines():
            try:
                d = json.loads(line)
                got[d["id"]] = d
            except (json.JSONDecodeError, KeyError):
                continue
        return [SystemAnswer(i.item_id, self.name, "rag_own_retrieval", got[i.item_id]["answer"], "ok",
                             round(got[i.item_id]["latency_s"], 3), extra={"citations": got[i.item_id]["citations"]})
                if i.item_id in got else
                SystemAnswer(i.item_id, self.name, "rag_own_retrieval", "", "error",
                             extra={"stderr": proc.stderr[-2000:]}) for i in items]


class PendingSystem:
    def __init__(self, name: str, reason: str):
        self.name, self.reason = name, reason

    def answer_batch(self, items: list[EvalItem]) -> list[SystemAnswer]:
        return [SystemAnswer(i.item_id, self.name, i.mode, "", "pending", extra={"reason": self.reason})
                for i in items]
