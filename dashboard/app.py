"""Read-only dashboard of the recorded QLoRA results. Run from the repository root:

    streamlit run dashboard/app.py
"""
import streamlit as st

st.set_page_config(page_title="QLoRA fine-tuning results", layout="wide")

# No page icons: Streamlit would load them as tab icons from an outside server.
PAGES = [
    st.Page("views/overview.py", title="Overview", default=True),
    st.Page("views/training.py", title="Model & training"),
    st.Page("views/dataset.py", title="Dataset"),
    st.Page("views/compare.py", title="Compare answers"),
    st.Page("views/metrics.py", title="Metrics"),
    st.Page("views/errors.py", title="Error analysis"),
    st.Page("views/limitations.py", title="Limitations"),
]
st.navigation(PAGES).run()
