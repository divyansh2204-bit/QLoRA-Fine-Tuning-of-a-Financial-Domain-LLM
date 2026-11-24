"""Teacher-model dataset generation (run in Colab, notebook 01) with incremental saving and resume.

KNOWLEDGE-DISTILLATION DISCLOSURE: instructions and responses are written by a larger teacher model
(default Qwen/Qwen2.5-7B-Instruct) from real annual-report excerpts. Training the student on them is a form of
knowledge distillation: the student learns the teacher's phrasing, and any teacher error that survives the
automatic checks. Numbers are checked against the source excerpt; wording, definitions and directions
("increased"/"decreased") are not verified by a human.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Callable

from .io_utils import append_jsonl, done_ids
from .prompts import PROMPT_VERSION, build_teacher_messages

_JSON_RE = re.compile(r"\{.*\}", re.S)
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.I | re.M)


def parse_teacher_output(raw: str) -> tuple[dict[str, str] | None, str | None]:
    """Extract {"instruction", "response"} from the teacher's raw text. Returns (parsed, error)."""
    s = _FENCE_RE.sub("", (raw or "").strip())
    m = _JSON_RE.search(s)
    if not m:
        return None, "no_json_object"
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None, "invalid_json"
    if not isinstance(d, dict):
        return None, "not_an_object"
    ins, resp = d.get("instruction"), d.get("response")
    if not isinstance(ins, str) or not isinstance(resp, str):
        return None, "missing_keys"
    ins, resp = ins.strip(), resp.strip()
    if not ins or not resp:
        return None, "empty_field"
    extra = sorted(set(d) - {"instruction", "response"})
    return {"instruction": ins, "response": resp, **({"_extra_keys": extra} if extra else {})}, None


def max_new_tokens_for(category: str, cfg: dict[str, Any]) -> int:
    return int(cfg.get("max_new_tokens", {}).get(category, cfg.get("default_max_new_tokens", 256)))


def run_generation(plan: list[dict[str, Any]], out_path: str | Path, generate_fn: Callable, *,
                   gen_cfg: dict[str, Any], teacher_meta: dict[str, Any], log: Callable[[str], None] = print,
                   limit: int | None = None) -> dict[str, Any]:
    """Generate one output per plan item, appending to `out_path` after every batch; resumable.

    generate_fn(batch_messages, max_new_tokens) -> list of objects with .text/.n_input_tokens/.n_output_tokens/
    .truncated/.batch_latency_s  (see finllm.inference.generate_batch). Mockable for tests.
    """
    done = done_ids(out_path)
    todo = [p for p in plan if p["id"] not in done]
    if limit is not None:
        todo = todo[:limit]
    log(f"plan: {len(plan)} items; already generated: {len(done)}; to do now: {len(todo)}")
    bs = int(gen_cfg.get("batch_size", 8))
    # group by category (same max_new_tokens), then by length so padding is small
    todo.sort(key=lambda p: (p["task_category"], len(p["text"])))
    t_start = time.time()
    n_done = 0
    for i in range(0, len(todo), bs):
        batch = todo[i:i + bs]
        cats = {p["task_category"] for p in batch}
        mnt = max(max_new_tokens_for(c, gen_cfg) for c in cats)
        msgs = [build_teacher_messages(p) for p in batch]
        results = generate_fn(msgs, mnt)
        rows = []
        for p, r in zip(batch, results):
            parsed, err = parse_teacher_output(r.text)   # truncation is recorded separately and rejected later
            rows.append({
                "id": p["id"], "task_category": p["task_category"], "term": p.get("term"),
                "chunk_id": p["chunk_id"], "doc_id": p["doc_id"],
                "raw_output": r.text, "parsed": parsed, "parse_error": err, "truncated": bool(r.truncated),
                "n_input_tokens": r.n_input_tokens, "n_output_tokens": r.n_output_tokens,
                "batch_latency_s": round(r.batch_latency_s, 3), "max_new_tokens": mnt,
                "teacher": teacher_meta, "prompt_version": p.get("prompt_version") or PROMPT_VERSION,
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            })
        append_jsonl(out_path, rows)
        n_done += len(batch)
        el = time.time() - t_start
        rate = n_done / el if el else 0
        eta = (len(todo) - n_done) / rate / 60 if rate else float("nan")
        n_err = sum(1 for r in rows if r["parse_error"])
        log(f"[{n_done}/{len(todo)}] batch of {len(batch)} ({'/'.join(sorted(cats))}) in "
            f"{results[0].batch_latency_s if results else 0:.1f}s; parse errors in batch: {n_err}; "
            f"ETA {eta:.1f} min")
    return {"generated_now": n_done, "previously_done": len(done), "seconds": round(time.time() - t_start, 1)}
