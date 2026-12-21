import pandas as pd
import streamlit as st

from dashlib import data, ui

b, internal = data.benchmark_summary(), data.internal_summary()

ui.page("Metrics")
st.markdown("All scores come from fixed rules in code. No AI judge was used.")

st.header("Benchmark: 20 questions")
st.markdown("17 can be answered from the reports and 3 cannot. One answerable question is worth about 6 percentage points, "
            "so differences of one or two questions mean little.")
charts = [("factual_correct", "Answered correctly (of 17)"),
          ("correct_abstention", "Unanswerable questions correctly refused (of 3)"),
          ("over_abstention", "Answerable questions wrongly refused (of 17, lower is better)"),
          ("answers_with_unsupported_numbers", "Answers with unsupported numbers (of 20, lower is better)")]
for start in (0, 2):
    for col, (metric, title) in zip(st.columns(2), charts[start:start + 2]):
        with col:
            ui.show(ui.benchmark_bars(metric), f"bench_{metric}", title)
st.dataframe(pd.DataFrame([{
    "System": s["label"], "Correct": b[k]["factual_correct"], "Number match": b[k]["number_match"],
    "Correctly refused": b[k]["correct_abstention"], "Wrongly refused": b[k]["over_abstention"],
    "Unsupported numbers": b[k]["answers_with_unsupported_numbers"], "Format OK": b[k]["format_ok"],
} for k, s in data.SYSTEMS.items()]), hide_index=True)

st.header("Internal test: 46 items")
st.markdown("Generated questions about two reports the model never trained on, answered with the matching excerpt. The "
            "references were written by the teacher model.")
METRICS = {"rouge_l_f1": "Closeness to the teacher's wording (ROUGE-L F1)", "ref_number_recall": "Reference numbers repeated",
           "numbers_grounded": "All numbers found in the excerpt", "source_line_ok": "Exact source line",
           "abstention_ok": "Refused or answered as it should"}
for start in (0, 3):
    for col, m in zip(st.columns(3), list(METRICS)[start:start + 3]):
        values = [internal[k]["all"][m] for k in ("base", "finetuned")]
        with col:
            ui.show(ui.bars(["Base", "Fine-tuned"], values, [f"{v:.3f}" for v in values],
                            [ui.COLORS["base"], ui.COLORS["ft"]], x_max=1), f"internal_{m}", METRICS[m])
rows = []
for cat in internal["base"]:
    for key, name in (("base", "Base"), ("finetuned", "Fine-tuned")):
        r = internal[key][cat]
        rows.append({"Category": "All" if cat == "all" else data.CATEGORY_LABELS[cat], "System": name, "Items": r["n"],
                     **{METRICS[m]: "n/a" if r[m] is None else f"{r[m]:.3f}" for m in METRICS}})
with st.expander("Results per category"):
    st.dataframe(pd.DataFrame(rows), hide_index=True)

st.header("Latency")
st.dataframe(pd.DataFrame([{"System": s["label"], "Mean seconds per question": f"{b[k]['mean_latency_s']:.2f}",
                            "Hardware": "Mac, Ollama (search + answer)" if k == "rag_7b" else
                            "Colab T4 GPU (batch of 4, time ÷ 4)"} for k, s in data.SYSTEMS.items()]), hide_index=True)
st.warning("The RAG system ran on different hardware, so its latency cannot be compared with the other rows.",
           icon=":material/warning:")

st.header("What each metric means")
st.markdown("""
**Benchmark**

- **Correct:** the model answered, and every required number and date from the reference appears in the answer. This is a
  rule about numbers and dates: it does not check whether the rest of the sentence is right.
- **Number match:** every required number appears, whatever the comma style (27,14,715 equals 2,714,715). It applies to
  the 15 questions that need a number.
- **Correctly refused:** the model declined to answer one of the 3 questions the reports cannot answer.
- **Wrongly refused:** the model declined to answer a question that the reports can answer.
- **Unsupported numbers:** the answer has at least one number that is not in the sources it was given, the evidence pages,
  the question or the reference. Years are ignored. Such numbers are probably invented.
- **Format OK:** not cut off, no stray code or chat symbols, at most 1,200 characters, and large rupee amounts have a unit.

**Internal test**

- **ROUGE-L F1:** how closely the wording follows the teacher's reference, from 0 to 1. It measures style, not truth.
- **Reference numbers repeated:** the share of the reference's numbers that also appear in the answer.
- **All numbers found in the excerpt:** the share of answers in which every number appears in the excerpt with the same unit.
- **Exact source line:** the share of answers that end with exactly the expected “Source: …” line.
- **Refused or answered as it should:** refused when the excerpt had no answer, and answered otherwise.
""")
st.caption("Definitions follow src/finllm/evaluation/metrics.py in the repository.")
