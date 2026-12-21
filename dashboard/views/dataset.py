import pandas as pd
import streamlit as st

from dashlib import data, ui

p = data.load_json("pipeline.json")
splits = p["splits"]
BANKS = {"axis": "Axis Bank", "hdfc": "HDFC Bank", "icici": "ICICI Bank", "kotak": "Kotak Mahindra Bank", "sbi": "SBI"}


def report(doc_id: str) -> str:
    bank, year = doc_id.split("_")
    return f"{BANKS[bank]} {year.upper()}"


ui.page("Dataset")
st.markdown(f"**{p['final']} examples** built from {p['n_reports']} annual reports of five banks: "
            f"{p['teacher_examples']} written by a teacher model ({p['teacher']['model']}, {p['teacher']['quantization']}) "
            f"that passed automatic checks, and {p['abstention_examples']} abstention examples that pair a question with an "
            "excerpt that does not answer it.")

st.subheader("From report text to training examples")
stages = {"Text chunks in the reports": p["chunks_total"], "Eligible after exclusions": p["eligible"],
          "Candidates generated": p["candidates"], "Final examples": p["final"]}
ui.show(ui.bars(list(stages), list(stages.values()), [f"{v:,}" for v in stages.values()], ui.COLORS["base"],
                x_max=p["chunks_total"]), "funnel", "Items at each stage")
quality = sum(p["excluded_quality"].values())
st.markdown(f"""
- **{p['excluded_leakage_unique']:,} chunks** were removed because they could give away benchmark answers, and
  **{quality:,}** because they were unsuitable for any task or badly extracted.
- The **{p['candidates']}** candidates are a planned sample of the eligible chunks, not everything that qualified.
- The final count is **{p['teacher_examples']}** accepted candidates plus **{p['abstention_examples']}** derived
  abstention examples.
""")

st.subheader("Split by report")
st.markdown("Each report belongs to one split only, so validation and test use reports the model never trained on.")
c = st.columns(3)
for col, (name, title) in zip(c, (("train", "Training"), ("validation", "Validation"), ("test", "Test"))):
    col.metric(title, splits[name]["n"])
    docs = splits[name]["docs"]
    col.caption(f"{len(docs)} reports" if name == "train" else ", ".join(map(report, docs)))
with st.expander("Examples per category and split"):
    st.dataframe(pd.DataFrame([{"Category": data.CATEGORY_LABELS[k], "Training": splits["train"]["categories"].get(k, 0),
                                "Validation": splits["validation"]["categories"].get(k, 0),
                                "Test": splits["test"]["categories"].get(k, 0), "Total": n}
                               for k, n in p["final_categories"].items()]), hide_index=True)
with st.expander("Why candidates were rejected"):
    st.dataframe(pd.DataFrame(p["removal_waterfall"].items(), columns=["First check failed", "Candidates"]),
                 hide_index=True)

st.subheader("Real examples")
st.caption("Excerpts trimmed; source: public bank annual reports. Answers were written by the teacher model and checked "
           "automatically, not by a person.")
examples = data.load_json("dataset_examples.json")["examples"]
cats = list(dict.fromkeys(e["category"] for e in examples))
choice = st.selectbox("Category", ["All", *cats], format_func=lambda k: data.CATEGORY_LABELS.get(k, k),
                      key="example_category")
for e in examples:
    if choice not in ("All", e["category"]):
        continue
    with st.container(border=True):
        st.caption(f"{data.CATEGORY_LABELS[e['category']]} · {e['split']} split · {e['source']}")
        st.markdown("**Question**")
        ui.text_box(e["instruction"])
        left, right = st.columns(2)
        with left:
            st.markdown("**Excerpt given to the model (trimmed)**")
            ui.text_box(e["context_trimmed"])
        with right:
            st.markdown("**Target answer**")
            ui.text_box(e["response"] + (f"\n\n{e['source_line']}" if e["source_line"] else ""), ui.COLORS["ft"])
