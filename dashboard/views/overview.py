import streamlit as st

from dashlib import data, ui

b, i = data.benchmark_summary(), data.internal_summary()
p = data.load_json("pipeline.json")
base_cb, ft_cb, base_ctx, ft_ctx, rag = (b[k] for k in data.SYSTEMS)

ui.page("Fine-tuning a small LLM on bank annual reports")

st.markdown(f"""
**Fine-tuning made the small model better behaved, not more accurate.** It learned to refuse, to cite in the right
format and to invent fewer numbers. It did not get more facts right, and without sources it now also refuses
{data.count(ft_cb['over_abstention'])} of the 17 answerable questions. The RAG system, which uses a larger 7B model, was
the most accurate.
""")

c = st.columns(4)
c[0].metric("Correct, no sources", f"{base_cb['factual_correct']} → {ft_cb['factual_correct']}")
c[1].metric("Correct, with RAG's sources", f"{base_ctx['factual_correct']} → {ft_ctx['factual_correct']}")
c[2].metric("Correct, RAG system (7B)", rag["factual_correct"])
c[3].metric("Wrongly refused, no sources", f"{base_cb['over_abstention']} → {ft_cb['over_abstention']}")

st.caption("Arrows show base model → fine-tuned model. “No sources” means the model saw only the question.")

left, right = st.columns(2)
with left:
    ui.show(ui.benchmark_bars("factual_correct"), "ov_correct", "Answerable questions answered correctly (of 17)")
with right:
    ui.show(ui.benchmark_bars("answers_with_unsupported_numbers"), "ov_unsupported",
            "Answers containing an unsupported number (of 20, lower is better)")

st.subheader("What changed after fine-tuning")
st.markdown(f"""
| | Base | Fine-tuned |
|---|---|---|
| Unanswerable questions correctly refused, no sources | {base_cb['correct_abstention']} | {ft_cb['correct_abstention']} |
| Unanswerable questions correctly refused, with RAG's sources | {base_ctx['correct_abstention']} | {ft_ctx['correct_abstention']} |
| Answers with unsupported numbers, no sources | {base_cb['answers_with_unsupported_numbers']} | {ft_cb['answers_with_unsupported_numbers']} |
| Answers with unsupported numbers, with RAG's sources | {base_ctx['answers_with_unsupported_numbers']} | {ft_ctx['answers_with_unsupported_numbers']} |
| Exact source line on unseen reports | {i['base']['all']['source_line_ok']:.1%} | {i['finetuned']['all']['source_line_ok']:.1%} |
| **Answerable questions wrongly refused, no sources** | {base_cb['over_abstention']} | {ft_cb['over_abstention']} |
""")

st.subheader("The question and the approach")
st.markdown(f"""
Can a small open model answer questions about Indian bank annual reports better after fine-tuning, and how does that
compare with giving a model the right pages through retrieval (RAG)?

1. **Data.** A larger model ({p['teacher']['model'].split('/')[-1]}) wrote question-and-answer examples from
   {p['n_reports']} annual reports. {p['teacher_examples']} of them passed automatic checks, and
   {p['abstention_examples']} more were derived to teach the model to refuse, giving {p['final']} in total.
2. **Training.** Qwen2.5-1.5B-Instruct was trained with QLoRA: the model is compressed to 4 bits and only a small
   add-on (the adapter) is trained.
3. **Test.** The base model, the fine-tuned model and a separate RAG system answered the same 20 questions. The two
   small models were tested twice: with the question only ("closed-book"), and with the same sources the RAG system
   retrieved.
""")
