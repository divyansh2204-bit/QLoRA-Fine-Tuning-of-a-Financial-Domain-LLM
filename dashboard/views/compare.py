import pandas as pd
import streamlit as st

from dashlib import data, ui

LABEL = data.CATEGORY_LABELS
ERROR_SYSTEM = {"base_rag_context": "Base +ctx", "finetuned_rag_context": "FT +ctx", "rag_7b": "RAG 7B"}


def yes_no(value: str) -> str:
    return {"True": "yes", "False": "no"}.get(value, "n/a")


def verdict(score: dict) -> str:
    if score["answerable"] == "True":
        return "⊘ Refused" if score["abstained"] == "True" else \
            "✔ Scored correct" if score["factual_correct"] == "True" else "✘ Scored wrong"
    return "✔ Correctly refused" if score["correct_abstention"] == "True" else "✘ Should have refused"


def pick(items: list[dict], id_key: str, prefix: str) -> dict:
    left, right = st.columns([1, 3])
    cats = list(dict.fromkeys(i["category"] for i in items))
    cat = left.selectbox("Category", ["All", *cats], format_func=lambda k: LABEL.get(k, k), key=f"{prefix}_category")
    shown = {i[id_key]: i for i in items if cat in ("All", i["category"])}
    # labels must be unique: abstention items reuse the question of the example they were derived from
    number = {i[id_key]: n for n, i in enumerate(items, 1)}
    names = {k: f"{k if id_key == 'qid' else number[k]}: {i['question']}" for k, i in shown.items()}
    return shown[right.selectbox("Question", list(shown), format_func=names.get, key=f"{prefix}_question")]


def benchmark_tab() -> None:
    q = pick(data.load_json("benchmark.json")["questions"], "qid", "bench")
    scores = data.question_scores(q["qid"])
    st.markdown("**Question**")
    ui.text_box(q["question"])
    left, right = st.columns(2)
    with left:
        st.markdown("**Reference answer** :orange-badge[AI-drafted, needs human verification]")
        ui.text_box(q["reference_answer"])
    with right:
        st.markdown("**Evidence quotes from the reports**")
        if q["evidence"]:
            ui.text_box("\n".join(f"“{e['quote']}” ({e['doc_id']}, PDF p. {e['page']})" for e in q["evidence"]))
        else:
            st.caption("None: this question cannot be answered from the reports.")

    st.subheader("Recorded answers")
    for col, (key, system) in zip(st.columns(5), data.SYSTEMS.items()):
        with col:
            st.markdown(f"**{system['label']}**")
            st.caption(verdict(scores[key]))
            ui.text_box(q["answers"][key]["answer"], ui.COLORS[system["family"]])

    notes = [e for e in data.load_json("error_analysis.json")["categories"] if e["Q"] == q["qid"]]
    if notes:
        names = {v: data.SYSTEMS[k]["label"] for k, v in ERROR_SYSTEM.items()}
        st.markdown("**Notes from the error analysis** (written by Claude, not a human reviewer)")
        ui.text_box("\n".join(f"{names[e['System']]}: {e['Category']}" for e in notes))

    st.subheader("Scores for this question")
    rows = []
    for key, system in data.SYSTEMS.items():
        s, a = scores[key], q["answers"][key]
        rows.append({"System": system["label"], "Result": verdict(s), "Number match": yes_no(s["number_match"]),
                     "Date match": yes_no(s["string_match"]), "Unit match": yes_no(s["unit_match"]),
                     "Unsupported numbers": s["unsupported_numbers"] or "none", "Latency (s)": a["latency_s"],
                     "Input tokens": "n/a" if a["input_tokens"] is None else f"{a['input_tokens']:,}"})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption("Scores are simple automatic rules: an answer can be scored correct even if part of it is wrong. RAG "
               "latency was measured on different hardware and is not comparable.")

    st.subheader("Sources the RAG system retrieved")
    if q["rag_sources"]:
        st.dataframe(pd.DataFrame([{"Rank": n, "Source": s["label"], "Cited in its answer": "yes" if s["cited"] else "no"}
                                   for n, s in enumerate(q["rag_sources"], 1)]), hide_index=True)
        st.caption("The same sources were given to both small models in the “+ RAG's sources” columns. Labels only: the "
                   "retrieved text is not published.")
    else:
        st.caption("None. The report this question needs is not in the collection, so the RAG system refused before "
                   "searching, and the small models got no sources either.")


def internal_tab() -> None:
    st.markdown("46 generated questions about two reports the model never trained on. Both models saw the matching "
                "excerpt. The excerpts are not published here, although some answers repeat sentences from them. References were written by the teacher model, so a high score means "
                "“close to the teacher”, not “true”.")
    item = pick(data.load_json("internal_test.json")["items"], "id", "internal")
    df = data.load_scores("internal_test_scores.csv")
    scores = {r["system"]: r for r in df[df["id"] == item["id"]].to_dict("records")}
    st.caption(f"{LABEL[item['category']]} · {item['source']}")
    cols = st.columns(3)
    with cols[0]:
        st.markdown("**Teacher's reference answer**")
        ui.text_box(item["reference_answer"])
    for col, key, name, family in ((cols[1], "base", "Base 1.5B", "base"), (cols[2], "finetuned", "Fine-tuned 1.5B", "ft")):
        with col:
            st.markdown(f"**{name}**")
            ui.text_box(item["answers"][key]["answer"], ui.COLORS[family])
    rows = []
    for name, system in (("Base 1.5B", data.BASE), ("Fine-tuned 1.5B", data.FT)):
        s = scores[system]
        recall = s["ref_number_recall"]
        rows.append({"System": name, "ROUGE-L F1": f"{float(s['rouge_l_f1']):.3f}",
                     "Reference numbers repeated": f"{float(recall):.0%}" if recall else "n/a",
                     "Numbers found in excerpt": yes_no(s["numbers_grounded"]),
                     "Exact source line": yes_no(s["source_line_ok"]),
                     "Refused / answered as it should": yes_no(s["abstention_ok"])})
    st.dataframe(pd.DataFrame(rows), hide_index=True)


ui.page("Compare answers")
one, two = st.tabs(["Benchmark (20 questions)", "Internal test (46 items)"])
with one:
    benchmark_tab()
with two:
    internal_tab()
