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


UNPACK_GEN = r"""
# Unpack the ONE input zip you uploaded to /content (file browser, left sidebar -> folder icon -> upload).
#   generation_inputs.zip   -> round 1 (all 660 planned items, prompt gen-v1)
#   regeneration_inputs.zip -> round 2 (only the items that failed round 1, improved prompt gen-v2)
import glob, json, os, zipfile, pathlib
WORK = pathlib.Path("/content/work"); WORK.mkdir(exist_ok=True)
regen = sorted(glob.glob("/content/regeneration_inputs*.zip"))
gen = sorted(glob.glob("/content/generation_inputs*.zip"))
if regen:
    INPUT_ZIP = regen[-1]
elif gen:
    INPUT_ZIP = gen[-1]
else:
    raise FileNotFoundError("Upload generation_inputs.zip (round 1) or regeneration_inputs.zip (round 2) to /content "
                            "first (file browser -> upload), then re-run.")
with zipfile.ZipFile(INPUT_ZIP) as z:
    for n in z.namelist():
        assert not n.startswith("/") and ".." not in pathlib.PurePosixPath(n).parts, n
    z.extractall(WORK)
os.chdir(WORK)
M = json.load(open("MANIFEST.json"))
PLAN = M.get("plan_file", "data/generation/generation_plan.jsonl")
PREFIX = M.get("output_prefix", "generation_outputs")
OUTDIR = M.get("outputs_dir", "outputs/generation")
print(f"MODE: {M.get('mode', 'generation').upper()}  input={INPUT_ZIP}  plan={PLAN} ({M['plan_items']} items)  "
      f"prompt={M.get('prompt_versions', ['gen-v1'])}  outputs -> {OUTDIR}")

# OPTIONAL RESUME after the VM was recycled: also upload the last <PREFIX>_*.zip you downloaded from this notebook;
# it is restored so finished items are skipped. (Same VM: nothing needed, /content/work/outputs survives restarts.)
OUT = WORK / OUTDIR
prev = sorted(glob.glob(f"/content/{PREFIX}_*.zip"))
if prev and not OUT.exists():
    with zipfile.ZipFile(prev[-1]) as z:
        z.extractall(OUT)
    print("restored previous progress from", prev[-1])
OUT.mkdir(parents=True, exist_ok=True)
"""


def nb01() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md(r"""
# 01 — Generate the instruction dataset (teacher model, Colab T4)

**Round 1 input:** `generation_inputs.zip` → output `generation_outputs_<timestamp>.zip`.
**Round 2 (regeneration) input:** `regeneration_inputs.zip` → output `regeneration_outputs_<timestamp>.zip`.
Upload ONE of them to `/content`; the notebook detects the mode from the file name. Put the downloaded output zip
in `results/colab/generation/` of the project.

What this does: the teacher model **Qwen/Qwen2.5-7B-Instruct** (Apache-2.0, not gated, 4-bit NF4) writes one
question + answer for each planned annual-report excerpt (already filtered so that no excerpt touches the held-out
benchmark's evidence pages, quotes or answer figures). Round 2 regenerates only the items that failed the
automatic checks of round 1, with an improved prompt (`gen-v2`); the checks themselves are unchanged.

**Knowledge-distillation disclosure:** the dataset is written by a larger teacher model; training a smaller model on
it is a form of knowledge distillation. Numbers are checked automatically against the source excerpt (exact value
and unit); nothing is reviewed by a human, and records are labelled at most `auto-checked`.

* Runtime on a T4: round 1 (660 items) took 35 min of generation; round 2 (364 items) ≈ 20–25 min + model load.
* No Google Drive, no secrets, no Hugging Face login.
* **Resuming:** every batch is appended to the outputs JSONL. If the kernel restarts, run all cells again:
  finished items are skipped. If the VM is recycled, upload the last output zip you downloaded together with the
  input zip; it is restored and generation continues. The "package progress now" cell can be run any time.
"""),
        code(GPU_CHECK),
        code(UNPACK_GEN),
        code(PIP),
        md("### Quick check: generate 8 items first and look at them (they are kept; nothing is wasted)"),
        code(r"""
!python scripts/generate_dataset.py --plan {PLAN} --config configs/generation.yaml --out-dir {OUTDIR} --limit 8
import json, sys
sys.path.insert(0, "src")
from finllm.io_utils import read_jsonl
for r in read_jsonl(f"{OUTDIR}/raw_generations.jsonl")[:8]:
    print("-" * 100); print(r["id"], "|", r.get("prompt_version"), "| parse_error:", r["parse_error"], "| truncated:", r["truncated"])
    print(json.dumps(r["parsed"], ensure_ascii=False, indent=1) if r["parsed"] else r["raw_output"][:500])
"""),
        md("### Full generation (resumable — re-run this cell after any interruption)"),
        code(r"""
!python scripts/generate_dataset.py --plan {PLAN} --config configs/generation.yaml --out-dir {OUTDIR}
"""),
        md("### Preliminary automatic checks (format, unit-aware numbers, quality; the authoritative checks incl. "
           "leakage, duplicates and splits run locally in Phase C)"),
        code(r"""
import sys
sys.path.insert(0, "src")
from finllm.io_utils import read_jsonl
from finllm.validation import build_record, validate_record, failure_summary
plan = {p["id"]: p for p in read_jsonl(PLAN)}
raw = {r["id"]: r for r in read_jsonl(f"{OUTDIR}/raw_generations.jsonl")}
recs = [validate_record(build_record(plan[i], raw[i])) for i in raw]
ok = sum(r["verification_status"] == "auto-checked" for r in recs)
print(f"generated {len(raw)}/{len(plan)}; passing preliminary checks: {ok}")
fs = failure_summary(recs)
for k, v in list(fs["failure_reasons"].items())[:15]: print(f"{v:5d}  {k}")
"""),
        md("### Package progress now (optional, any time) / final output zip"),
        code(r"""
import shutil, sys
sys.path.insert(0, "src")
from finllm.colab import package_outputs
shutil.copy("MANIFEST.json", f"{OUTDIR}/input_MANIFEST.json")
zip_path = package_outputs(OUTDIR, PREFIX)
"""),
        md(r"""
**Done.** Download the zip printed above (file browser → `/content` → ⋮ → Download) and put it in
`results/colab/generation/` of the project on your Mac (keep the round-1 zip there too). Then ask for Phase C.
"""),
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
