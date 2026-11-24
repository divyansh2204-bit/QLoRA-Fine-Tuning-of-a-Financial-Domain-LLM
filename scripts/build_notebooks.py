#!/usr/bin/env python
"""Generate notebooks/01_generate_dataset_colab.ipynb and notebooks/02_train_qlora_colab.ipynb.

The notebooks are thin: every substantive step calls a script from the uploaded bundle, so the code that runs in
Colab is the same code that is tested locally.
"""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]


def md(s: str):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s: str):
    return nbf.v4.new_code_cell(s.strip())


GPU_CHECK = r'''
# Stop immediately (with a clear message) if this runtime has no GPU.
import torch
if not torch.cuda.is_available():
    raise RuntimeError(
        "NO GPU DETECTED. Runtime -> Change runtime type -> T4 GPU, then Runtime -> Restart session and "
        "run all cells again. Nothing has been generated or trained.")
p = torch.cuda.get_device_properties(0)
print(f"GPU: {p.name}, {p.total_memory/1e9:.1f} GB, compute capability {p.major}.{p.minor}, torch {torch.__version__}")
import shutil; print(f"free disk: {shutil.disk_usage('/content').free/1e9:.0f} GB")
'''


def unpack_cell(input_zip: str, resume_glob: str, outputs_sub: str) -> str:
    return rf'''
# Unpack the ONE input zip you uploaded to /content (Colab file browser, left sidebar -> folder icon -> upload).
import glob, os, zipfile, pathlib
WORK = pathlib.Path("/content/work"); WORK.mkdir(exist_ok=True)
INPUT_ZIP = "/content/{input_zip}"
if not os.path.exists(INPUT_ZIP):
    cands = sorted(glob.glob("/content/{input_zip.replace('.zip', '')}*.zip"))
    if not cands:
        raise FileNotFoundError("Upload {input_zip} to /content first (file browser -> upload), then re-run.")
    INPUT_ZIP = cands[-1]
with zipfile.ZipFile(INPUT_ZIP) as z:
    for n in z.namelist():
        assert not n.startswith("/") and ".." not in pathlib.PurePosixPath(n).parts, n
    z.extractall(WORK)
os.chdir(WORK)
print("unpacked", INPUT_ZIP, "->", WORK); print(open("MANIFEST.json").read())

# OPTIONAL RESUME after the VM was recycled: if you also uploaded an outputs zip downloaded earlier from this
# notebook ({resume_glob}), restore it so finished work is skipped. (Within the same VM nothing is needed:
# /content/work/outputs survives kernel restarts and browser disconnects.)
OUT = WORK / "outputs" / "{outputs_sub}"
prev = sorted(glob.glob("/content/{resume_glob}"))
if prev and not OUT.exists():
    with zipfile.ZipFile(prev[-1]) as z:
        z.extractall(OUT)
    print("restored previous progress from", prev[-1])
OUT.mkdir(parents=True, exist_ok=True)
'''


PIP = r'''
# Pinned dependencies (torch: Colab's preinstalled CUDA build is kept; its version is recorded in the outputs).
!pip install -q -r requirements-colab.txt
import importlib.metadata as md
for p in ["torch", "transformers", "peft", "accelerate", "datasets", "bitsandbytes"]:
    print(p, md.version(p))
'''


def nb01() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md(r'''
# 01 — Generate the instruction dataset (teacher model, Colab T4)

**Input:** `generation_inputs.zip` (upload to `/content`). **Output:** `generation_outputs_<timestamp>.zip`
(download it and put it in `results/colab/generation/` of the project).

What this does: the teacher model **Qwen/Qwen2.5-7B-Instruct** (Apache-2.0, not gated, 4-bit NF4) writes one
question + answer for each of the planned annual-report excerpts (`data/generation/generation_plan.jsonl`, already
filtered so that no excerpt touches the held-out benchmark's evidence pages, quotes or answer figures).

**Knowledge-distillation disclosure:** the dataset is written by a larger teacher model; training a smaller model on
it is a form of knowledge distillation. Numbers are checked automatically against the source excerpt (exact value
and unit); nothing is reviewed by a human, and records are labelled at most `auto-checked`.

* Runtime: about 1–1.5 h on a T4 for ~660 items (plus ~5 min model download). Greedy decoding (reproducible).
* No Google Drive, no secrets, no Hugging Face login.
* **Resuming:** every batch is appended to `outputs/generation/raw_generations.jsonl`. If the kernel restarts,
  just run all cells again: finished items are skipped. If the whole VM is recycled, upload the last
  `generation_outputs_*.zip` you downloaded together with the input zip; it is restored and generation continues.
  Use the "package progress now" cell at any time to download a progress zip.
'''),
        code(GPU_CHECK),
        code(unpack_cell("generation_inputs.zip", "generation_outputs_*.zip", "generation")),
        code(PIP),
        md("### Quick check: generate 8 items first and look at them (they are kept; nothing is wasted)"),
        code(r'''
!python scripts/generate_dataset.py --plan data/generation/generation_plan.jsonl --config configs/generation.yaml --out-dir outputs/generation --limit 8
import json, sys
sys.path.insert(0, "src")
from finllm.io_utils import read_jsonl
for r in read_jsonl("outputs/generation/raw_generations.jsonl")[:8]:
    print("-" * 100); print(r["id"], "| parse_error:", r["parse_error"], "| truncated:", r["truncated"])
    print(json.dumps(r["parsed"], ensure_ascii=False, indent=1) if r["parsed"] else r["raw_output"][:500])
'''),
        md("### Full generation (resumable — re-run this cell after any interruption)"),
        code(r'''
!python scripts/generate_dataset.py --plan data/generation/generation_plan.jsonl --config configs/generation.yaml --out-dir outputs/generation
'''),
        md("### Preliminary automatic checks (format + unit-aware numbers; the authoritative checks incl. leakage "
           "run locally in Phase C)"),
        code(r'''
import sys, collections
sys.path.insert(0, "src")
from finllm.io_utils import read_jsonl
from finllm.validation import build_record, validate_record, failure_summary
plan = {p["id"]: p for p in read_jsonl("data/generation/generation_plan.jsonl")}
raw = {r["id"]: r for r in read_jsonl("outputs/generation/raw_generations.jsonl")}
recs = [validate_record(build_record(plan[i], raw[i])) for i in raw]
ok = sum(r["verification_status"] == "auto-checked" for r in recs)
print(f"generated {len(raw)}/{len(plan)}; passing preliminary checks: {ok}")
fs = failure_summary(recs)
for k, v in list(fs["failure_reasons"].items())[:15]: print(f"{v:5d}  {k}")
'''),
        md("### Package progress now (optional, any time) / final output zip"),
        code(r'''
import json, shutil, sys
sys.path.insert(0, "src")
from finllm.colab import package_outputs
shutil.copy("MANIFEST.json", "outputs/generation/input_MANIFEST.json")
zip_path = package_outputs("outputs/generation", "generation_outputs")
'''),
        md(r'''
**Done.** Download the zip printed above (file browser → `/content` → right-click → Download) and put it in
`results/colab/generation/` of the project on your Mac. Then ask for Phase C.
'''),
    ]
    return nb


def nb02() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md(r'''
# 02 — Baseline evaluation → QLoRA training → fine-tuned evaluation (Colab T4)

**Input:** `training_inputs.zip` (upload to `/content`). **Output:** `training_outputs_<timestamp>.zip`
(download it and put it in `results/colab/training/` of the project).

Student model: **Qwen/Qwen2.5-1.5B-Instruct** (Apache-2.0, not gated), loaded in 4-bit NF4; LoRA adapters on all
linear layers (see `configs/qlora_t4.yaml` and docs/TRAINING_GUIDE.md).

Steps: (1) base-model answers on the evaluation sets, (2) QLoRA training with validation loss and checkpoints,
(3) the same evaluation with the adapter, (4) loss curves and scores, (5) one output zip.
The base and fine-tuned models get byte-identical prompts and greedy decoding.

* Runtime: roughly 1.5–2.5 h on a T4 (baseline ≈ 20–30 min, training ≈ 30–60 min, fine-tuned eval ≈ 20–30 min).
* **Resuming:** evaluation answers are appended per batch and skipped when re-run; training resumes from the
  last checkpoint (`outputs/training/checkpoints`). Within the same VM, just re-run all cells. If the VM was
  recycled, upload the last `training_progress_*.zip` (from the "package progress" cell) with the input zip.
'''),
        code(GPU_CHECK),
        code(unpack_cell("training_inputs.zip", "training_progress_*.zip", "")),
        code(PIP),
        code(r'''
import json
m = json.load(open("MANIFEST.json")); print("dataset counts:", m["counts"])
'''),
        md("### 1. Baseline: base model (4-bit) on all evaluation sets"),
        code(r'''
!python evaluation/evaluate.py --system base --out-dir outputs/eval
'''),
        md("### 2. QLoRA training (resumes from the last checkpoint if interrupted)"),
        code(r'''
!python scripts/train.py --config configs/qlora_t4.yaml --train data/dataset/train.jsonl --val data/dataset/validation.jsonl --out outputs/training
'''),
        md("### 3. Loss curves"),
        code(r'''
!python scripts/make_plots.py --log outputs/training/log_history.json --out outputs/plots/loss_curve.png
from IPython.display import Image, display
display(Image("outputs/plots/loss_curve.png"))
'''),
        md("### 4. Fine-tuned model (base + adapter) on the same evaluation sets"),
        code(r'''
!python evaluation/evaluate.py --system finetuned --adapter outputs/training/adapter --out-dir outputs/eval
'''),
        md("### 5. Scores (deterministic; the RAG comparison is added locally in Phase D)"),
        code(r'''
!python evaluation/score.py --eval-dir outputs/eval --out-dir outputs/eval/scores
'''),
        code(r'''
# A few side-by-side examples
import sys; sys.path.insert(0, "src")
from finllm.io_utils import read_jsonl
b = {r["item_id"]: r for r in read_jsonl("outputs/eval/base/benchmark_closed_book.jsonl")}
f = {r["item_id"]: r for r in read_jsonl("outputs/eval/finetuned/benchmark_closed_book.jsonl")}
for k in list(b)[:5]:
    print("=" * 100); print(b[k]["question"]); print("--- base:", b[k]["answer"][:600]); print("--- fine-tuned:", f[k]["answer"][:600])
'''),
        md("### Package progress (optional, any time — includes the last checkpoint for resuming)"),
        code(r'''
import sys; sys.path.insert(0, "src")
from finllm.colab import package_outputs
progress_zip = package_outputs("outputs", "training_progress")
'''),
        md("### 6. Final output zip (adapter, logs, plots, answers, scores, metadata; no optimizer checkpoints)"),
        code(r'''
import json, shutil, sys
sys.path.insert(0, "src")
from finllm.colab import env_metadata, package_outputs
meta = env_metadata(); meta["input_manifest"] = json.load(open("MANIFEST.json"))
json.dump(meta, open("outputs/run_metadata.json", "w"), indent=2)
zip_path = package_outputs("outputs", "training_outputs", exclude_dirs=("checkpoints",))
'''),
        md(r'''
**Done.** Download the zip printed above and put it in `results/colab/training/` of the project, then ask for
Phase D. (The adapter inside the zip is ~70 MB; it is git-ignored and never committed.)
'''),
    ]
    return nb


def main() -> None:
    meta = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "T4"}, "language_info": {"name": "python"}}
    for name, nb in [("01_generate_dataset_colab.ipynb", nb01()), ("02_train_qlora_colab.ipynb", nb02())]:
        nb.metadata.update(meta)
        nbf.validate(nb)
        p = ROOT / "notebooks" / name
        p.parent.mkdir(exist_ok=True)
        nbf.write(nb, p)
        print("wrote", p)


if __name__ == "__main__":
    main()
