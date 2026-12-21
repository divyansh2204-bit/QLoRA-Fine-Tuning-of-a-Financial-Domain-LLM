# Results dashboard

A read-only Streamlit app that shows the recorded results of this project. It does not run a model, needs no GPU or
secrets, and makes no network calls of its own.

## Run it

From the repository root, with Python 3.12:

```bash
python3.12 -m venv ~/.venvs/qlora-dashboard
~/.venvs/qlora-dashboard/bin/pip install -r dashboard/requirements.txt
~/.venvs/qlora-dashboard/bin/streamlit run dashboard/app.py
```

Tests (also need `pytest`): `~/.venvs/qlora-dashboard/bin/python -m pytest tests/test_dashboard.py -q`

On Streamlit Community Cloud, set the main file path to `dashboard/app.py` and Python to 3.12.

## What is recorded

Base and fine-tuned answers come from the Colab T4 run that ended on 24 Nov 2026 at 22:55 UTC. The RAG system's answers
are the saved outputs of the separate RAG project, which ran on different hardware.

| File in `dashboard/data/` | Contents | Source |
|---|---|---|
| `benchmark.json` | 20 questions, references, evidence quotes, five answers each, RAG source labels | `data/benchmark/questions.json`, Colab outputs, `data/rag/rag_outputs.jsonl` |
| `internal_test.json` | 46 items, base and fine-tuned answers | `data/dataset/test.jsonl`, Colab outputs |
| `dataset_examples.json` | 12 real examples, excerpts cut to 400 characters | `data/dataset/` |
| `pipeline.json` | counts from chunks to final examples | leakage, generation-plan and dataset reports |
| `error_analysis.json` | the two tables of the error analysis | `results/evaluation/error_analysis.md` |
| other `.json` and `.csv` files | exact copies | `results/training/`, `results/evaluation/` |

The full source excerpts, model weights and adapter are not included. Some sources are git-ignored, so
`scripts/export_dashboard_data.py` only works in the original project folder. The app needs only `dashboard/data/`.
