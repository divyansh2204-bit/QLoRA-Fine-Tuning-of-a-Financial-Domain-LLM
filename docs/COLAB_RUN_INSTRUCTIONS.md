# Colab run instructions

Two GPU runs are needed, both on a **free Google Colab T4**, both executed by the project owner:

| Part | Notebook | Upload | Download → put in | Status |
|---|---|---|---|---|
| 1 | `notebooks/01_generate_dataset_colab.ipynb` | `colab_inputs/generation_inputs.zip` | `generation_outputs_<timestamp>.zip` → `results/colab/generation/` | **done** (2026-11-24, 660 items, 35 min generation) |
| 1b | same notebook 01 (regeneration mode) | `colab_inputs/regeneration_inputs.zip` | `regeneration_outputs_<timestamp>.zip` → `results/colab/generation/` | **done** (2026-11-24, 412 items, 26 min generation) |
| 2 | `notebooks/02_train_qlora_colab.ipynb` | `colab_inputs/training_inputs.zip` | `training_outputs_<timestamp>.zip` → `results/colab/training/` | **done** (24 Nov 2026, 22:55 UTC / 25 Nov IST, one session) |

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

### What you need

* `colab_inputs/training_inputs.zip` (≈0.7 MB; **rebuilt 2026-11-25 after the "H" → "₹" glyph normalisation and the
  exclusion of 2 misleading records** — use this version, not an earlier download): code (`src/finllm`, `scripts/train.py`, `scripts/make_plots.py`,
  `evaluation/evaluate.py|score.py|compare.py`), `configs/qlora_t4.yaml`, `configs/eval.yaml`,
  `requirements-colab.txt`, the dataset splits (**train 379, validation 43, test 46**; document-level), the 20-question
  benchmark, the RAG generator's sources for each benchmark question, the 37 gold pages (for the unsupported-number
  metric) and the dataset report. `MANIFEST.json` lists SHA-256 hashes.
* GPU: **T4 (16 GB)**. Student Qwen2.5-1.5B-Instruct in 4-bit NF4 (~1.3 GB weights). Peak VRAM during training is
  expected well under 15 GB (2 sequences × ≤ 1,080 tokens; measured max length 1,080); evaluation prompts with RAG
  context are up to 7,424 tokens.
* Colab disk: ~4 GB (model download ~3.1 GB + checkpoints).

### Steps

1. Colab → **File → Upload notebook** → `notebooks/02_train_qlora_colab.ipynb` from the project.
2. **Runtime → Change runtime type → T4 GPU → Save.** A fresh runtime is best (Runtime → Disconnect and delete
   runtime first if you reuse the generation VM; the 7B teacher is not needed any more).
3. File browser → `/content` → upload **`training_inputs.zip`** (keep the name).
4. **Runtime → Run all.** Cell by cell:
   1. GPU check — stops with a message if there is no GPU.
   2. Unzip to `/content/work` (optional resume: see below) and print the manifest.
   3. `pip install -r requirements-colab.txt` (same pins as the generation run).
   4. Prints the dataset counts: must be `{'train': 379, 'validation': 43, 'test': 46}` (7 records carry
      `normalised_fields`).
   5. **Baseline:** `evaluation/evaluate.py --system base` — the 4-bit base model answers the 20 benchmark questions
      closed-book, the same 20 with the RAG sources, and the 46 internal test items; answers + latency saved per
      batch to `outputs/eval/base/*.jsonl`.
   6. **Training:** `scripts/train.py --config configs/qlora_t4.yaml …` — 72 optimizer steps (3 epochs × 24),
      loss logged every 2 steps, validation loss and a checkpoint every 10 steps, best checkpoint (lowest validation
      loss) kept as the adapter in `outputs/training/adapter`. Prints the trainable parameter count (~18.5 M).
   7. **Loss curves:** `outputs/plots/loss_curve.png` (shown in the notebook).
   8. **Fine-tuned:** the same evaluation with the adapter → `outputs/eval/finetuned/*.jsonl`.
   9. **Scores:** `evaluation/score.py` → `outputs/eval/scores/` (benchmark table printed). The RAG comparison is added
      locally in Phase D.
   10. Five side-by-side examples (base vs fine-tuned).
   11. Optional "package progress" cell (includes checkpoints, for resuming on a new VM).
   12. **Final zip** `training_outputs_<YYYYMMDD_HHMMSS>.zip` (adapter, logs, loss plot, all answers, scores,
       `run_metadata.json` with GPU and package versions; optimizer checkpoints excluded). Its name is printed in a
       framed box.
5. Download the final zip (file browser → `/content` → ⋮ → Download) and put it in **`results/colab/training/`**
   of the project (do not unzip). Then ask for Phase D.

### Runtime (measured on a T4, run ended 24 Nov 2026, 22:55 UTC / 25 Nov IST; the original estimates are kept in the table for comparison)

| Step | Estimate |
|---|---|
| pip install | 1–2 min |
| base model download + load | 2–4 min |
| baseline evaluation (86 items: 20 closed-book, 20 with ~6,400-token RAG context, 46 internal) | 10–25 min (measured: 42 s load + 165 s generation) |
| QLoRA training, 72 steps × 16 sequences of ~860 tokens + 7 validation passes | 25–50 min (measured: 1,376 s ≈ 23 min; peak 6.59 GB) |
| fine-tuned evaluation | 10–25 min (measured: 8 s load + 300 s generation) |
| **total** | **≈ 1–1.75 h** |

### Resume

* **Kernel restart / disconnect, same VM:** **Runtime → Run all** again. Evaluation skips answers already saved;
  training resumes from the newest `outputs/training/checkpoints/checkpoint-*`; a finished training run is not
  repeated.
* **VM recycled:** run the "package progress" cell whenever you can (e.g. after the baseline and after training) and
  download `training_progress_*.zip`. On a new VM upload `training_inputs.zip` **and** that progress zip; it is
  restored into `outputs/` before anything runs.

### Troubleshooting

| Symptom | Fix |
|---|---|
| `NO GPU DETECTED` | switch to a T4 runtime and restart the session |
| dataset counts differ from 379/43/46 | wrong zip uploaded; re-upload `training_inputs.zip` from `colab_inputs/` |
| `CUDA out of memory` in evaluation | in `/content/work/configs/eval.yaml` set `batch_size: 2` (or 1) and re-run the cell; saved answers are kept |
| `CUDA out of memory` in training | in `configs/qlora_t4.yaml` set `per_device_train_batch_size: 1` and `gradient_accumulation_steps: 16` (same effective batch), re-run; report that you changed it |
| loss is `nan` or the run stops with an error | do not change other settings; package progress, download it and report the last printed lines |

### What you hand back

Only `training_outputs_<timestamp>.zip` → `results/colab/training/`. It is git-ignored; the adapter (~70 MB) is
never committed.
