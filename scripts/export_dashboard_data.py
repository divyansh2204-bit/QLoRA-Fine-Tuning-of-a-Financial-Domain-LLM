"""Export the recorded results the Streamlit dashboard shows into dashboard/data/ (local files only, no model runs).

Reads saved outputs (some of them git-ignored) and writes small JSON/CSV files that contain no source-chunk text apart
from the evidence quotes already committed in data/benchmark/questions.json and dataset excerpts of <= 400 characters.
Nothing is estimated: a value that is missing in the source is exported as null, and a missing record is an error.

    python scripts/export_dashboard_data.py
"""
from __future__ import annotations

import csv
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dashboard" / "data"
EVAL = ROOT / "results" / "colab" / "training" / "unpacked" / "eval"
MAX_CONTEXT = 400
MAX_TOTAL_BYTES = 1_000_000

RAG = "rag_qwen2.5-7b"
BASE = "base:Qwen2.5-1.5B-Instruct"
FT = "finetuned:Qwen2.5-1.5B-Instruct"
# key -> (system, mode) exactly as in benchmark_scores.csv
SYSTEMS = {
    "base_closed_book": (BASE, "closed_book"),
    "finetuned_closed_book": (FT, "closed_book"),
    "base_rag_context": (BASE, "rag_context"),
    "finetuned_rag_context": (FT, "rag_context"),
    "rag_7b": (RAG, "rag_own_retrieval"),
}

# Hand-picked for readability: two per category; one validation example, the rest from train.
EXAMPLE_IDS = [
    "sbi_fy2024_mpnet_c500_00167__fact_extraction",
    "hdfc_fy2023_mpnet_c500_00295__fact_extraction",
    "axis_fy2023_mpnet_c500_00015__comparison",
    "hdfc_fy2024_mpnet_c500_00339__comparison",
    "axis_fy2023_mpnet_c500_00333__unit_interpretation",
    "hdfc_fy2024_mpnet_c500_00496__unit_interpretation",
    "hdfc_fy2025_mpnet_c500_00853__summary",
    "axis_fy2026_mpnet_c500_00089__summary",
    "sbi_fy2024_mpnet_c500_00017__terminology",
    "kotak_fy2025_mpnet_c500_00352__terminology",
    "sbi_fy2025_mpnet_c500_00249__abstention",
    "axis_fy2024_mpnet_c500_00610__abstention",
]

COPIES = {
    "results/training": ["log_history.json", "run_config.json", "run_metadata.json", "training_summary.json",
                         "eval_run_summary_base.json", "eval_run_summary_finetuned.json"],
    "results/evaluation": ["summary.json", "benchmark_scores.csv", "internal_test_scores.csv"],
}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(name: str, obj) -> None:
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def trim_context(context: str, response: str) -> str:
    """At most MAX_CONTEXT characters around the response's first figure (years skipped), cut ends marked with '…'."""
    text = re.sub(r"\s+", " ", context).strip()
    if len(text) <= MAX_CONTEXT:
        return text
    body = response.split("\n\nSource:")[0]
    pos = next((p for n in re.findall(r"\d[\d,.]*\d", body)
                if not re.fullmatch(r"20\d\d", n) and (p := text.find(n)) >= 0), 0)
    width = MAX_CONTEXT - 2
    start = max(0, min(pos - width // 2, len(text) - width))
    piece, cut_end = text[start:start + width], start + width < len(text)
    if start and " " in piece:                      # drop the partial words at the cut ends
        piece = piece.split(" ", 1)[1]
    if cut_end and " " in piece:
        piece = piece.rsplit(" ", 1)[0]
    return ("…" if start else "") + piece + ("…" if cut_end else "")


def source_label(src: dict) -> str:
    """Company, year and page range only: never chunk text."""
    first, last = src["page_start"], src["page_end"]
    pages = f"PDF p. {first}" if first == last else f"PDF pp. {first}-{last}"
    return f"{src['company']}, Annual Report {src['fy_label']}, {pages}"


def model_answer(rec: dict) -> dict:
    return {"answer": rec["answer"], "latency_s": rec["latency_s"], "input_tokens": rec["n_input_tokens"],
            "output_tokens": rec["n_output_tokens"]}


def export_benchmark() -> None:
    bench = read_json(ROOT / "data/benchmark/questions.json")
    with (ROOT / "results/evaluation/benchmark_scores.csv").open(encoding="utf-8", newline="") as fh:
        scores = {(r["system"], r["mode"], r["qid"]): r for r in csv.DictReader(fh)}
    saved = {}
    for key, folder, mode in (("base_closed_book", "base", "closed_book"),
                              ("finetuned_closed_book", "finetuned", "closed_book"),
                              ("base_rag_context", "base", "rag_context"),
                              ("finetuned_rag_context", "finetuned", "rag_context")):
        saved[key] = {r["meta"]["qid"]: model_answer(r) for r in read_jsonl(EVAL / folder / f"benchmark_{mode}.jsonl")}
    rag = {r["qid"]: r for r in read_jsonl(ROOT / "data/rag/rag_outputs.jsonl")}
    saved["rag_7b"] = {
        qid: {"answer": r["answer"], "latency_s": round((r["retrieval_ms"] + (r.get("generation_ms") or 0)) / 1000, 3),
              "input_tokens": (r.get("llm_usage") or {}).get("prompt_tokens"),
              "output_tokens": (r.get("llm_usage") or {}).get("output_tokens")} for qid, r in rag.items()}

    questions = []
    for q in bench["questions"]:
        qid = q["id"]
        answers = {}
        for key, (system, mode) in SYSTEMS.items():
            score = scores[(system, mode, qid)]
            answers[key] = {**saved[key][qid], "abstained": score["abstained"] == "True"}
        if rag[qid]["abstained"] != answers["rag_7b"]["abstained"]:
            raise ValueError(f"{qid}: the RAG project's own abstention flag differs from the scored one")
        cited = {c["chunk_id"] for c in rag[qid]["citations"] or []}
        questions.append({
            "qid": qid, "question": q["question"], "category": q["question_type"], "answerable": q["answerable"],
            "reference_answer": q["expected_answer"], "reference_status": q["verification_status"],
            "evidence": [{"doc_id": g["doc_id"], "page": g["page"], "quote": g["evidence_quote"]}
                         for g in q["gold_evidence"]],
            "rag_sources": [{"label": source_label(c), "cited": c["chunk_id"] in cited}
                            for c in rag[qid]["retrieved_chunks"] or []],
            "rag_abstention_reason": rag[qid]["abstention_reason"],
            "answers": answers,
        })
    write_json("benchmark.json", {"benchmark_version": bench["benchmark_version"], "questions": questions})


def export_internal_test() -> None:
    records = {r["id"]: r for r in read_jsonl(ROOT / "data/dataset/test.jsonl")}
    answers = {k: {r["meta"]["record_id"]: model_answer(r) for r in read_jsonl(EVAL / k / "internal_test.jsonl")}
               for k in ("base", "finetuned")}
    items = [{"id": rid, "category": r["task_category"], "question": r["instruction"],
              "reference_answer": r["response"], "source": source_label(r["source"]),
              "answers": {k: answers[k][rid] for k in answers}} for rid, r in records.items()]
    write_json("internal_test.json", {"note": "The excerpts given to the models are not exported.", "items": items})


def export_dataset_examples() -> None:
    records = {r["id"]: r for split in ("train", "validation")
               for r in read_jsonl(ROOT / f"data/dataset/{split}.jsonl")}
    out = []
    for rid in EXAMPLE_IDS:
        r = records[rid]
        body, _, line = r["response"].partition("\n\nSource:")
        out.append({"id": rid, "category": r["task_category"], "split": r["split"], "instruction": r["instruction"],
                    "context_trimmed": trim_context(r["context"], r["response"]), "response": body,
                    "source_line": f"Source:{line}" if line else None, "source": source_label(r["source"])})
    write_json("dataset_examples.json", {"examples": out})


def export_pipeline() -> None:
    leak = read_json(ROOT / "data/source/leakage_report.json")
    plan = read_json(ROOT / "data/generation/generation_plan_stats.json")
    report = read_json(ROOT / "results/dataset/dataset_report.json")
    teacher = read_json(ROOT / "data/generation/unpacked/run_metadata.json")["teacher"]
    quality = sum(leak["excluded_quality"].values())
    write_json("pipeline.json", {
        "chunks_total": leak["chunks_total"],
        # leakage reasons overlap, so the unique count is what remains after the quality exclusions
        "excluded_leakage_unique": leak["chunks_total"] - leak["eligible"] - quality,
        "excluded_leakage_by_reason_overlapping": leak["excluded_by_leakage_reason"],
        "excluded_quality": leak["excluded_quality"],
        "eligible": leak["eligible"],
        "candidates": plan["n_items"], "candidates_per_category": plan["per_category"],
        "n_reports": len(plan["per_doc"]),
        "teacher_examples": report["teacher_records_auto_checked"],
        "abstention_examples": report["abstention_auto_checked"],
        "final": report["final"], "final_categories": report["final_categories"],
        "splits": report["splits"], "removal_waterfall": report["removal_waterfall"], "teacher": teacher,
    })


def markdown_table(lines: list[str], header_start: str) -> list[dict]:
    i = next(n for n, line in enumerate(lines) if line.startswith(header_start))
    cells = lambda line: [c.strip() for c in line.strip().strip("|").split("|")]
    head, rows = cells(lines[i]), []
    for line in lines[i + 2:]:
        if not line.startswith("|"):
            break
        row = cells(line)
        if len(row) != len(head):
            raise ValueError(f"unexpected table row: {line}")
        rows.append(dict(zip(head, row)))
    return rows


def export_error_analysis() -> None:
    lines = (ROOT / "results/evaluation/error_analysis.md").read_text(encoding="utf-8").splitlines()
    write_json("error_analysis.json", {"outcomes": markdown_table(lines, "| Q | Type |"),
                                       "categories": markdown_table(lines, "| Q | System |")})


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    export_benchmark()
    export_internal_test()
    export_dataset_examples()
    export_pipeline()
    export_error_analysis()
    for folder, names in COPIES.items():
        for name in names:
            shutil.copyfile(ROOT / folder / name, OUT / name)
    files = sorted(p for p in OUT.iterdir() if p.is_file())
    for p in files:
        print(f"{p.stat().st_size:>8,}  {p.relative_to(ROOT)}")
    total = sum(p.stat().st_size for p in files)
    print(f"{total:>8,}  total")
    if total >= MAX_TOTAL_BYTES:
        raise SystemExit("dashboard/data must stay under 1 MB")


if __name__ == "__main__":
    main()
