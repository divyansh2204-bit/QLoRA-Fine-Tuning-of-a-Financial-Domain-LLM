import streamlit as st

from dashlib import ui

ui.page("Limitations")
st.markdown("""
- **The benchmark is small.** It has 20 questions, 17 of them answerable. A difference of one or two questions is noise.
- **The reference answers were drafted by an AI** and still need human verification.
- **Fine-tuning changed behaviour, not knowledge.** The model learned when to refuse and how to format an answer. It did
  not learn the facts in the reports.
- **The RAG comparison is not like for like.** The RAG system uses a 7B model and the fine-tuned model has 1.5B
  parameters, so model size and retrieval both affect the gap.
- **The training answers came from another model.** The internal test therefore measures closeness to that teacher, not
  truth.
- **The scoring rules are simple.** They look for the right numbers and dates, so an answer can be scored correct even
  when part of it is wrong. The error analysis page lists such cases.
- **There was one training run with one seed**, so the results have no measure of variation.
- **Latency is not comparable** between the RAG system and the others, because they ran on different hardware.
- **There is no live model here.** A 1.5B model needs about 3 GB of memory in half precision, more than Streamlit
  Community Cloud's free tier provides (about 2.7 GB), and there is no GPU, so every answer is a recording.
- **The trained adapter is not published.**
""")
