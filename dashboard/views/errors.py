import pandas as pd
import streamlit as st

from dashlib import data, ui

e = data.load_json("error_analysis.json")
NAMES = {"Base CB": "Base, closed-book", "FT CB": "Fine-tuned, closed-book", "Base +ctx": "Base + RAG's sources",
         "FT +ctx": "Fine-tuned + RAG's sources", "RAG 7B": "RAG system, 7B"}

ui.page("Error analysis")
st.warning("Error categories assigned by Claude, not a human reviewer. The reference answers were also drafted by an AI and "
           "still need human verification.", icon=":material/warning:")

st.subheader("Outcome of every question")
st.markdown("✔ scored correct (or correctly refused) · ✘ wrong (or should have refused) · ⊘ refused an answerable question. "
            "“unsupp.” counts numbers found in none of the sources.")
df = pd.DataFrame(e["outcomes"]).rename(columns={"Q": "Question", **NAMES})
df["Type"] = df["Type"].map(data.CATEGORY_LABELS)
st.table(df.set_index("Question"))

st.subheader("What went wrong")
st.markdown("Covers answers given with sources, and the RAG system. “Gold” means the reference answer.")
left, right = st.columns(2)
systems = list(dict.fromkeys(r["System"] for r in e["categories"]))
system = left.selectbox("System", ["All", *systems], format_func=lambda k: NAMES.get(k, k), key="error_system")
qids = list(dict.fromkeys(r["Q"] for r in e["categories"]))
qid = right.selectbox("Question", ["All", *qids], key="error_question")
rows = [{"Question": r["Q"], "System": NAMES[r["System"]], "Error": r["Category"]} for r in e["categories"]
        if system in ("All", r["System"]) and qid in ("All", r["Q"])]
if rows:
    st.table(pd.DataFrame(rows).set_index("Question"))
else:
    st.caption("No error was recorded for this combination.")
