# Colab run instructions

Two GPU runs are needed, both on a **free Google Colab T4**, both executed by the project owner:

| Part | Notebook | Upload | Download → put in | Status |
|---|---|---|---|---|
| 1 | `notebooks/01_generate_dataset_colab.ipynb` | `colab_inputs/generation_inputs.zip` | `generation_outputs_<timestamp>.zip` → `results/colab/generation/` | **done** (2026-11-24, 660 items, 35 min generation) |
| 1b | same notebook 01 (regeneration mode) | `colab_inputs/regeneration_inputs.zip` | `regeneration_outputs_<timestamp>.zip` → `results/colab/generation/` | **ready to run — NEXT** |
| 2 | `notebooks/02_train_qlora_colab.ipynb` | `colab_inputs/training_inputs.zip` | `training_outputs_<timestamp>.zip` → `results/colab/training/` | written in Phase C (the input zip does not exist yet) |

Neither notebook uses Google Drive, secrets or a Hugging Face login: both models are public and not gated.

---

## Part 1 — dataset generation (Phase B1)

### What you need

* A Google account with Colab (free tier is enough).
* The file `colab_inputs/generation_inputs.zip` from this project (≈0.6 MB). It contains the code (`src/finllm`,
  `scripts/generate_dataset.py`), `configs/generation.yaml`, the pinned `requirements-colab.txt`, the
  generation plan (660 leakage-filtered excerpts with their task category) and the leakage report.
* GPU: **T4 (16 GB)**. VRAM used: about 6–8 GB (Qwen2.5-7B-Instruct in 4-bit NF4 + batch of 8).
* Colab disk: about 16 GB for the teacher download (Colab has far more).

### Steps

1. Open <https://colab.research.google.com> → **File → Upload notebook** → choose
   `notebooks/01_generate_dataset_colab.ipynb` from this project.
2. **Runtime → Change runtime type → Hardware accelerator: T4 GPU → Save.**
3. Open the file browser (folder icon in the left sidebar). You are in `/content`. Click the upload icon and upload
   **`generation_inputs.zip`** (keep the name). Wait until the upload finishes.
4. **Runtime → Run all.** You may see a warning that the notebook was not authored by Google → *Run anyway*.
5. What happens, cell by cell:
   1. GPU check — if there is no GPU, the notebook **stops with a message** telling you to switch to a T4.
   2. Unzip the input into `/content/work` and print `MANIFEST.json` (should say `"plan_items": 660`).
   3. `pip install -r requirements-colab.txt` (transformers 5.22.2, peft 0.21.3, accelerate 1.15.0,
      datasets 5.1.0, bitsandbytes 0.50.2; Colab's own torch is kept). Takes ~1–2 min. A pip warning about
      dependency conflicts of *other* preinstalled Colab packages can be ignored if the versions print correctly.
   4. **Quick check:** downloads the teacher (~15 GB, ~3–8 min), generates 8 items and prints them. Look at them:
      each should be a JSON object with an `instruction` and a `response`.
   5. **Full generation** of the remaining ~652 items. Progress lines show batch time, parse errors and an ETA.
   6. Preliminary automatic checks (format and unit-aware number grounding) with a pass count and the top
      failure reasons. The authoritative checks (incl. leakage, duplicates, splits) run on the Mac in Phase C.
   7. Packages `outputs/generation/` into **`generation_outputs_<YYYYMMDD_HHMMSS>.zip`** in `/content` and prints
      its name in a framed box.
6. Download that zip: file browser → `/content` → ⋮ next to the file → **Download**.
7. On the Mac, put it in **`results/colab/generation/`** of this project (do not unzip; do not rename is fine
   either way). Then ask for Phase C.

### Expected runtime (estimate, not measured)

| Step | Estimate |
|---|---|
| pip install | 1–2 min |
| teacher download + load (first time) | 4–10 min |
| 660 generations, batch 8, greedy, ~1,050 prompt tokens + ≤ 256–384 new tokens | 50–90 min |
| **total** | **≈ 1–1.75 h** |

The free tier can disconnect after inactivity or ~a few hours; keep the tab open.

### If something interrupts the run (resume)

* Every finished batch is appended (and fsync'ed) to `/content/work/outputs/generation/raw_generations.jsonl`.
* **Kernel crash / restart / browser disconnect, same VM:** just **Runtime → Run all** again. Items already in the
  file are skipped; a half-written last line is ignored and regenerated.
* **VM recycled (all files gone):** at any time you can run the "Package progress now" cell and download the zip.
  To resume on a new VM, upload `generation_inputs.zip` **and** that `generation_outputs_*.zip`; the notebook
  restores it and continues where it stopped.
* If the free GPU quota is exhausted, wait (usually hours) and resume as above.

### Troubleshooting

| Symptom | Fix |
|---|---|
| `NO GPU DETECTED` | Runtime → Change runtime type → T4 GPU, then Runtime → Restart session → Run all |
| `Upload generation_inputs.zip to /content first` | the upload did not finish or went into a subfolder; upload to `/content` |
| `CUDA out of memory` | edit `configs/generation.yaml` in `/content/work` (`batch_size: 4`) and re-run the generation cell; finished items are kept |
| many `parse_error` in the quick check | stop and report it (copy the printed outputs); do not continue |
| pip resolver errors that stop the install | report the message; do not install other versions by hand |

### What you hand back

Only the output zip. It contains `raw_generations.jsonl` (one row per excerpt: raw teacher text, parsed JSON,
parse errors, token counts, timing, teacher name + revision, prompt version), `run_metadata.json` (GPU, package
versions, timing per session, prompts used) and the input manifest. It is git-ignored and never committed.

---

## Part 1b — regeneration of the failed items (Phase B1b)

**Why:** after the Phase C checks (incl. the disclosed instruction repair and the new quality checks), only **248 of
660** round-1 items passed — below the 300 minimum. The checks are not loosened. Instead the **412 failed items**
(same excerpts, same task categories) are regenerated once with an improved teacher prompt, `gen-v2`
(`src/finllm/prompts.py`): bank and FY required in every question, a complete-sentence answer naming the metric,
flat JSON, no "this part / the excerpt" questions, comparisons only when stated in the same sentence/table with a
direction that agrees with the figures, no targets reported as actuals, no "not provided" answers. The 248 accepted
items are kept as they are. Round-1 report: `results/dataset/round1_report.md`.

### Steps

Same notebook, same procedure as Part 1 — only the uploaded zip differs:

1. Open `notebooks/01_generate_dataset_colab.ipynb` in Colab (upload the **current** version from the project: it
   now has a regeneration mode) → **Runtime → Change runtime type → T4 GPU**.
2. Upload **`colab_inputs/regeneration_inputs.zip`** (≈0.4 MB) to `/content`. If you reuse an old VM where
   `generation_inputs.zip` is still present, that is fine: the regeneration zip takes precedence.
3. **Runtime → Run all.** The unpack cell must print
   `MODE: REGENERATION … plan=data/generation/regeneration_plan_v2.jsonl (412 items) prompt=['gen-v2'] outputs -> outputs/regeneration`.
   If it says `MODE: GENERATION`, the wrong zip was found — stop and check the uploaded file name.
4. Look at the 8 quick-check items: questions should now name the bank and FY (e.g. "… Axis Bank … FY2024 …"),
   answers should be full sentences, and every printed record should show `gen-v2`.
5. When it finishes, download **`regeneration_outputs_<YYYYMMDD_HHMMSS>.zip`** and put it in
   **`results/colab/generation/`** next to the round-1 zip (keep both). Then ask for Phase C again.

### Expected runtime (estimate from the measured round 1: 652 items in 2,115 s)

Install 1–2 min + teacher download/load 4–10 min + 412 items ≈ 22–35 min → **≈ 30–45 min**. VRAM ~6–8 GB.

### Resume

As in Part 1: re-run all cells after a kernel restart (finished items are skipped); after a VM recycle, upload
`regeneration_inputs.zip` **and** the last `regeneration_outputs_*.zip` you downloaded. Round-1 and round-2 outputs
use separate folders and zip names, so they cannot be mixed up.

### What happens next (Phase C, on the Mac)

`scripts/build_dataset.py --generation-zip <round1.zip> <round2.zip>`: the round-2 attempt replaces round 1 for the
412 regenerated ids, every check (unchanged) runs on every item, and the real count is reported. If ≥ 300 teacher
examples pass, the dataset is split and `colab_inputs/training_inputs.zip` + Part 2 are written; if not, the real
number is reported and no training zip is built.

---

## Part 2 — QLoRA training and evaluation (Phase B2)

**PENDING — not yet written.** Written in Phase C once at least 300 teacher examples pass and
`colab_inputs/training_inputs.zip` exists (after Part 1b). Notebook 02 is already in `notebooks/` but cannot be run
before that.
