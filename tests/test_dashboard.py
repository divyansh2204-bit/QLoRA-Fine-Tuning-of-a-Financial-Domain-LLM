"""Read-only dashboard: every page renders, every headline figure is recomputed from per-question scores, and no source
text or weights are published. Needs dashboard/requirements.txt; skipped in the training environment."""
import csv
import html
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DASH, DATA = ROOT / "dashboard", ROOT / "dashboard" / "data"
sys.path.insert(0, str(DASH))
from dashlib import data as dash_data, ui  # noqa: E402

BANNER = ("Recorded outputs: base and fine-tuned answers from a Colab T4 run (24 Nov 2026); RAG answers saved from the "
          "separate RAG project. No model runs on this page.")
VIEWS = sorted(p.name for p in (DASH / "views").glob("*.py"))
ANSWER_KEYS = {"base_closed_book", "finetuned_closed_book", "base_rag_context", "finetuned_rag_context", "rag_7b"}


def load(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def rows(name):
    with (DATA / name).open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def render(view):
    at = AppTest.from_file(str(DASH / "views" / view), default_timeout=30).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def page_text(at):
    return "\n".join([m.value for kind in ("markdown", "caption", "info", "warning") for m in at.get(kind)]
                     + [f"{m.label}: {m.value}" for m in at.metric])


def boxes(at):
    """Text of the escaped answer boxes."""
    return [html.unescape(re.sub(r"^<div[^>]*>|</div>$", "", h.proto.body)) for h in at.get("html")]


def recompute_benchmark():
    groups = defaultdict(list)
    for r in rows("benchmark_scores.csv"):
        groups[f"{r['system']} | {r['mode']}"].append(r)
    out = {}
    for name, rs in groups.items():
        yes = lambda col, sel: f"{sum(r[col] == 'True' for r in sel)}/{len(sel)}"
        answerable = [r for r in rs if r["answerable"] == "True"]
        unanswerable = [r for r in rs if r["answerable"] == "False"]
        out[name] = {
            "n": len(rs), "factual_correct": yes("factual_correct", answerable),
            "number_match": yes("number_match", [r for r in answerable if r["number_match"]]),
            "over_abstention": yes("over_abstention", answerable),
            "correct_abstention": yes("correct_abstention", unanswerable),
            "answers_with_unsupported_numbers":
                f"{sum(int(r['n_unsupported_numbers']) > 0 for r in rs)}/{len(rs)}",
            "format_ok": yes("format_ok", rs),
            "mean_latency_s": round(sum(float(r["latency_s"]) for r in rs) / len(rs), 4),
        }
    return out


def recompute_internal():
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows("internal_test_scores.csv"):
        groups[r["system"]]["all"].append(r)
        groups[r["system"]][r["task_category"]].append(r)

    def mean(rs, col):
        vals = [{"True": 1.0, "False": 0.0}.get(r[col]) if r[col] in ("True", "False") else float(r[col])
                for r in rs if r[col] != ""]
        return round(sum(vals) / len(vals), 4) if vals else None

    return {s: {c: {"n": len(rs),
                    "numbers_grounded": mean([r for r in rs if r["task_category"] != "abstention"], "numbers_grounded"),
                    **{m: mean(rs, m) for m in ("ref_number_recall", "rouge_l_f1", "source_line_ok", "abstention_ok")}}
                for c, rs in cats.items()} for s, cats in groups.items()}


# ---- pages ----------------------------------------------------------------------------------------------------------

def test_app_entry_point_renders():
    at = AppTest.from_file(str(DASH / "app.py"), default_timeout=30).run()
    assert not at.exception and at.title[0].value


@pytest.mark.parametrize("view", VIEWS)
def test_every_page_renders_with_banner(view):
    assert [i.value for i in render(view).info] == [BANNER]


def test_navigation_lists_every_view():
    assert set(re.findall(r"views/(\w+\.py)", (DASH / "app.py").read_text())) == set(VIEWS)
    assert len(VIEWS) == 7


def test_compare_page_renders_every_benchmark_question():
    at = render("compare.py")
    for q in load("benchmark.json")["questions"]:
        at.selectbox(key="bench_question").set_value(q["qid"]).run()
        assert not at.exception, q["qid"]
        shown = boxes(at)
        for text in (q["question"], q["reference_answer"], *(a["answer"] for a in q["answers"].values())):
            assert text in shown, (q["qid"], text[:60])


def test_compare_page_renders_every_internal_item():
    at = render("compare.py")
    for item in load("internal_test.json")["items"]:
        at.selectbox(key="internal_question").set_value(item["id"]).run()
        assert not at.exception, item["id"]
        shown = boxes(at)
        for text in (item["reference_answer"], *(a["answer"] for a in item["answers"].values())):
            assert text in shown, (item["id"], text[:60])


@pytest.mark.parametrize("view,key", [("compare.py", "bench_category"), ("compare.py", "internal_category"),
                                      ("dataset.py", "example_category"), ("errors.py", "error_system"),
                                      ("errors.py", "error_question")])
def test_filters(view, key):
    at = render(view)
    n = len(at.selectbox(key=key).options)
    assert n > 2
    for i in range(n):
        at.selectbox(key=key).select_index(i).run()
        assert not at.exception, (key, i)


# ---- figures --------------------------------------------------------------------------------------------------------

def test_summary_equals_per_question_scores():
    summary = load("summary.json")
    bench = recompute_benchmark()
    assert set(bench) == set(summary["benchmark"])
    for name, got in bench.items():
        latency = got.pop("mean_latency_s")
        want = dict(summary["benchmark"][name])
        assert latency == pytest.approx(want.pop("mean_latency_s"), abs=1e-3)
        assert got == want
    internal = recompute_internal()
    assert set(internal) == set(summary["internal_test"])
    for system, cats in internal.items():
        assert set(cats) == set(summary["internal_test"][system])
        for cat, got in cats.items():
            assert got == pytest.approx(summary["internal_test"][system][cat], abs=1.01e-4), (system, cat)


def test_overview_shows_the_recomputed_figures():
    b = {k: recompute_benchmark()[" | ".join(s["id"])] for k, s in dash_data.SYSTEMS.items()}
    i = recompute_internal()
    base_cb, ft_cb, base_ctx, ft_ctx, rag = b.values()
    text = page_text(render("overview.py"))
    for line in (
        f"Correct, no sources: {base_cb['factual_correct']} → {ft_cb['factual_correct']}",
        f"Correct, with RAG's sources: {base_ctx['factual_correct']} → {ft_ctx['factual_correct']}",
        f"Correct, RAG system (7B): {rag['factual_correct']}",
        f"Wrongly refused, no sources: {base_cb['over_abstention']} → {ft_cb['over_abstention']}",
        f"correctly refused, no sources | {base_cb['correct_abstention']} | {ft_cb['correct_abstention']} |",
        f"correctly refused, with RAG's sources | {base_ctx['correct_abstention']} | {ft_ctx['correct_abstention']} |",
        "unsupported numbers, no sources | {} | {} |".format(
            *(x["answers_with_unsupported_numbers"] for x in (base_cb, ft_cb))),
        "unsupported numbers, with RAG's sources | {} | {} |".format(
            *(x["answers_with_unsupported_numbers"] for x in (base_ctx, ft_ctx))),
        f"also refuses\n{dash_data.count(ft_cb['over_abstention'])} of the 17 answerable questions",
        "Exact source line on unseen reports | {:.1%} | {:.1%} |".format(
            *(i[s]["all"]["source_line_ok"] for s in (dash_data.BASE, dash_data.FT))),
    ):
        assert line in text, line


def test_headline_findings_are_the_recorded_ones():
    """The written conclusions only hold for these values."""
    b = {k: recompute_benchmark()[" | ".join(s["id"])] for k, s in dash_data.SYSTEMS.items()}
    assert [x["factual_correct"] for x in b.values()] == ["0/17", "0/17", "9/17", "9/17", "14/17"]
    assert [x["over_abstention"] for x in b.values()] == ["0/17", "8/17", "0/17", "1/17", "2/17"]
    assert [x["correct_abstention"] for x in b.values()] == ["0/3", "3/3", "0/3", "3/3", "3/3"]
    assert [x["answers_with_unsupported_numbers"] for x in b.values()] == ["17/20", "5/20", "4/20", "2/20", "1/20"]


def test_charts_plot_the_summary_values():
    summary = dash_data.benchmark_summary()
    for metric in ("factual_correct", "correct_abstention", "over_abstention", "answers_with_unsupported_numbers"):
        bar = ui.benchmark_bars(metric).data[0]
        assert list(bar.text) == [summary[k][metric] for k in dash_data.SYSTEMS]
        assert [f"{v}/{t.split('/')[1]}" for v, t in zip(bar.x, bar.text)] == list(bar.text)


def test_training_page_figures():
    s, log = load("training_summary.json"), load("log_history.json")
    train, val = ui.loss_points()
    assert len(train) == sum("loss" in r for r in log) and train[-1]["step"] == s["global_step"] == 72
    assert [p["step"] for p in val] == [10, 20, 30, 40, 50, 60, 70, 72]
    best = min(val, key=lambda p: p["loss"])
    assert best["step"] == 30 and best["loss"] == s["best_metric"] and s["best_checkpoint"].endswith("-30")
    text = page_text(render("training.py"))
    for part in ("Training examples: 379", "Optimizer steps: 72", "Training time: 23 min", "Peak GPU memory: 6.59 GB",
                 "Trainable parameters: 18.46 M", "from 0.188 (step 10) to **0.148** at step 30", "0.150 at step 72"):
        assert part in text, part
    tables = " ".join(str(t.value.to_dict()) for t in render("training.py").table)
    for part in ("4-bit NF4", "float16 (fp16)", "'LoRA rank (r)': '16'", "'LoRA alpha': '32'", "'LoRA dropout': '0.05'",
                 "7: q_proj", "0.0002", "18,464,768"):
        assert part in tables, part


def test_dataset_page_figures():
    p = load("pipeline.json")
    assert (p["chunks_total"], p["excluded_leakage_unique"], p["eligible"], p["candidates"], p["final"]) == \
        (16128, 1000, 8372, 660, 468)
    assert p["teacher_examples"] + p["abstention_examples"] == p["final"] == 418 + 50
    assert p["candidates"] - sum(p["removal_waterfall"].values()) == p["teacher_examples"]
    assert {k: v["n"] for k, v in p["splits"].items()} == {"train": 379, "validation": 43, "test": 46}
    text = page_text(render("dataset.py"))
    for part in ("**468 examples**", "Training: 379", "Validation: 43", "Test: 46", "HDFC Bank FY2023, ICICI Bank FY2024",
                 "Axis Bank FY2025, Kotak Mahindra Bank FY2024", "Excerpts trimmed; source: public bank annual reports"):
        assert part in text, part


# ---- exported records -----------------------------------------------------------------------------------------------

def test_all_benchmark_answers_present_and_consistent_with_scores():
    questions = load("benchmark.json")["questions"]
    assert [q["qid"] for q in questions] == [f"Q{n:02d}" for n in range(1, 21)]
    for q in questions:
        assert set(q["answers"]) == ANSWER_KEYS
        assert q["reference_status"] == "NEEDS HUMAN VERIFICATION" and q["reference_answer"]
        for key, score in dash_data.question_scores(q["qid"]).items():
            a = q["answers"][key]
            assert a["answer"].strip() and len(a["answer"]) == int(score["answer_chars"])
            assert a["latency_s"] == pytest.approx(float(score["latency_s"]), abs=2e-3)
            assert a["abstained"] == (score["abstained"] == "True")
    sources = {q["qid"]: len(q["rag_sources"]) for q in questions}
    assert sources["Q18"] == 5 and sources["Q19"] == 0


def test_all_internal_items_present():
    items = load("internal_test.json")["items"]
    scores = {(r["system"], r["id"]): r for r in rows("internal_test_scores.csv")}
    assert len(items) == 46
    for item in items:
        assert "context" not in item and set(item["answers"]) == {"base", "finetuned"}
        for key, system in (("base", dash_data.BASE), ("finetuned", dash_data.FT)):
            answer = item["answers"][key]["answer"]
            assert answer.strip() and len(answer) == int(scores[system, item["id"]]["answer_chars"])


def test_dataset_examples():
    examples = load("dataset_examples.json")["examples"]
    counts = defaultdict(int)
    for e in examples:
        counts[e["category"]] += 1
        assert e["instruction"] and e["response"] and e["split"] in ("train", "validation")
    assert set(counts) == set(load("pipeline.json")["final_categories"]) and counts["abstention"] == 2


def test_error_analysis_matches_scores():
    e = load("error_analysis.json")
    assert len(e["outcomes"]) == 20 and len(e["categories"]) == 22
    columns = dict(zip(dash_data.SYSTEMS, ("Base CB", "FT CB", "Base +ctx", "FT +ctx", "RAG 7B")))
    for row in e["outcomes"]:
        for key, score in dash_data.question_scores(row["Q"]).items():
            good = "True" in (score["factual_correct"], score["correct_abstention"])
            assert row[columns[key]].startswith("✔") == good, (row["Q"], key)


def test_copied_files_are_identical_to_the_results():
    for folder in ("training", "evaluation"):
        for src in (ROOT / "results" / folder).iterdir():
            if (DATA / src.name).exists() and src.suffix in (".json", ".csv"):
                assert src.read_bytes() == (DATA / src.name).read_bytes(), src.name


# ---- nothing published that should not be ---------------------------------------------------------------------------

def strings(obj, key=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from strings(v, k)
    elif isinstance(obj, list):
        for v in obj:
            yield from strings(v, key)
    elif isinstance(obj, str):
        yield key, obj


def test_exported_contexts_are_at_most_400_characters():
    n = 0
    for path in DATA.glob("*.json"):
        for key, text in strings(load(path.name)):
            if "context" in key:
                n += key == "context_trimmed"
                assert len(text) <= 400, (path.name, len(text))
    assert n == len(load("dataset_examples.json")["examples"])


def test_no_rag_chunk_text_beyond_committed_quotes():
    """Longest word-for-word run shared with the RAG chunks: under 20 words in every exported field that is not already
    committed in questions.json, and under 40 in model answers, which may quote a sentence of their sources."""
    source = ROOT / "data/rag/benchmark_rag_contexts.jsonl"
    if not source.exists():
        pytest.skip("the git-ignored RAG chunk texts exist only in the original project folder")
    words = lambda s: re.findall(r"\w+", s.lower())
    n = 8
    grams = set()
    for line in source.read_text(encoding="utf-8").splitlines():
        for c in json.loads(line)["contexts"]:
            t = words(c["text"])
            grams.update(tuple(t[i:i + n]) for i in range(len(t) - n + 1))
    committed = {s for _, s in strings(json.loads((ROOT / "data/benchmark/questions.json").read_text(encoding="utf-8")))}
    checked = 0
    for path in DATA.iterdir():
        found = strings(load(path.name)) if path.suffix == ".json" else [("csv", path.read_text(encoding="utf-8"))]
        for key, text in found:
            if text in committed:
                continue
            checked += 1
            t, run, longest = words(text), 0, 0
            for i in range(len(t) - n + 1):
                run = run + 1 if tuple(t[i:i + n]) in grams else 0
                longest = max(longest, run + n - 1 if run else 0)
            assert longest < (40 if key == "answer" else 20), (path.name, key, longest, text[:80])
    assert checked > 500


def test_size_and_tracked_files():
    assert sum(p.stat().st_size for p in DATA.rglob("*") if p.is_file()) < 1_000_000
    tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split("\n")
    assert "dashboard/app.py" in tracked
    assert not [f for f in tracked if f.endswith((".safetensors", ".zip", ".bin", ".jsonl", ".pt", ".pth"))]


def test_app_uses_no_network_or_secrets():
    code = "\n".join(p.read_text(encoding="utf-8") for p in DASH.rglob("*.py"))
    assert not re.search(r"\b(requests|urllib|httpx|socket|st\.secrets|os\.environ|torch|transformers)\b", code)
    assert "icon" not in re.sub(r"#.*", "", (DASH / "app.py").read_text())   # tab icons load from an outside server
    assert "address" not in (ROOT / ".streamlit/config.toml").read_text()
