# Training guide

Status: implemented, smoke-tested locally, and **run for real on a Colab T4 (24 Nov 2026, 22:55 UTC / 25 Nov IST)**: 72 steps in 1,376 s
(23 min), peak GPU memory 6.59 GB, best validation loss 0.1476 at step 30 (kept as the adapter). See §6 and
IMPLEMENTATION_REPORT.md §9.1.

## 1. Hardware strategy (inspected 2026-11-24)

| Machine | What it has | What runs there |
|---|---|---|
| MacBook (Apple Silicon arm64, 16 GB RAM, 351 GB free disk) | CPU + Apple MPS, **no CUDA / NVIDIA GPU** | data import, plan, validation, splitting, tests, smoke training (tiny model, CPU), smoke inference, scoring, plots, docs |
| Google Colab free tier | NVIDIA **T4**, 16 GB VRAM, compute capability 7.5 (fp16 yes, **bf16 no**) | teacher generation (notebook 01), baseline eval, QLoRA training, fine-tuned eval (notebook 02) |

bitsandbytes 0.50.2 installs on macOS, but 4-bit NF4 kernels need CUDA, so `finllm.inference.load_model` refuses
4-bit loading without a CUDA device. No multi-gigabyte weights were downloaded locally: only the Qwen2.5 tokenizer
files (a few MB) and, for one manual generation smoke run, Qwen2.5-0.5B-Instruct (~1 GB, checked against 351 GB of
free disk and 16 GB RAM).

## 2. Models (licences verified on the Hugging Face model cards, 2026-11-24)

| Role | Model | Licence | Gated | Revision pinned |
|---|---|---|---|---|
| Student (fine-tuned) | `Qwen/Qwen2.5-1.5B-Instruct` | Apache-2.0 | no | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` |
| Teacher (data generation) | `Qwen/Qwen2.5-7B-Instruct` | Apache-2.0 | no | `a09a35458c702b33eeacc393d103063234e8bc28` |
| Local smoke only | `Qwen/Qwen2.5-0.5B-Instruct` | Apache-2.0 | no | `7ae557604adf67be50417f59c2c2f167def9a775` |

`Qwen/Qwen2.5-3B-Instruct` was rejected: its licence is the Qwen Research licence ("other"), not Apache-2.0.
Both model names are configurable (`configs/qlora_t4.yaml → model`, `configs/generation.yaml → teacher`). A 7B
student is possible on a T4 in 4-bit with a smaller batch and shorter sequences, but is **not** part of this project
and must not be claimed as trained.

Pinned libraries (`requirements-colab.txt`): transformers 5.22.2, peft 0.21.3, accelerate 1.15.0, datasets 5.1.0,
bitsandbytes 0.50.2; Colab's preinstalled CUDA torch is used and recorded. Locally: torch 2.14.1 + the same pins.

**Why not TRL / Unsloth?** TRL's `SFTTrainer` would work, but its masking options changed several times across
versions; this project implements tokenisation and loss masking explicitly (≈ 100 lines, fully unit-tested) and uses
the plain `transformers.Trainer`. Unsloth needs its own pinned stack and patches model code; it was not used, to keep
one reproducible environment for local tests and Colab.

## 3. Configuration explained (`configs/qlora_t4.yaml`)

| Key | Value | Why |
|---|---|---|
| `model.name` / `revision` | Qwen2.5-1.5B-Instruct @ pinned sha | 1–3B range, Apache-2.0, strong multilingual/number handling, ChatML template; revision pinned for reproducibility |
| `quantization.load_in_4bit` | true | QLoRA: frozen 4-bit base |
| `quant_type` | nf4 | optimal levels for normally distributed weights |
| `double_quant` | true | quantises the block scales too (~0.37 bit/param saved) |
| `compute_dtype` | float16 | T4 has no bf16 |
| `lora.r` | 16 | enough capacity for style/format/terminology adaptation; 18.5 M trainable params |
| `lora.alpha` | 32 | scaling α/r = 2 (common choice; keeps update size stable if r changes) |
| `lora.dropout` | 0.05 | light regularisation for a few hundred examples |
| `lora.target_modules` | q,k,v,o,gate,up,down | all linear layers (QLoRA paper: needed to match full fine-tuning) |
| `lora.bias` | none | biases frozen |
| `training.max_seq_length` | 2,048 | excerpts ~600–900 tokens + system + question + answer; longer ones dropped, never truncated |
| `num_train_epochs` | 3 | small dataset; best checkpoint by validation loss guards against over-fitting |
| `learning_rate` | 2e-4 | standard for LoRA/QLoRA at this scale |
| `lr_scheduler_type` / `warmup_ratio` | cosine / 0.05 | warm-up avoids early instability; cosine decay to 0 |
| `weight_decay` | 0.0 | adapters start at zero; dropout is the regulariser |
| `max_grad_norm` | 0.3 | QLoRA paper value |
| `per_device_train_batch_size` × `gradient_accumulation_steps` | 2 × 8 | effective batch 16 within T4 memory |
| `optim` | paged_adamw_8bit | 8-bit Adam states, paged on memory spikes |
| `fp16` / `bf16` | true / false | T4 |
| `gradient_checkpointing` | true | recompute activations, ~30 % slower, much less memory |
| `logging_steps` / `eval_steps` / `save_steps` | 2 / 10 / 10 | with ~60 optimizer steps: ~30 loss points, ~6 validation points, checkpoints every 10 steps |
| `save_total_limit` | 3 | bounded disk; enough to resume |
| `load_best_model_at_end` | true | the saved adapter is the lowest-validation-loss checkpoint |
| `seed` | 42 | data order, dropout, LoRA init (`data_seed` too) |

Expected scale (to be confirmed in Phase C/B2): ~300–400 training examples → ~20 optimizer steps per epoch →
~60 steps. Configuration consistency is validated before any GPU time (`finllm.training.validate_train_config`,
`tests/test_training_config.py`).

## 4. Pipeline

1. `scripts/import_rag_sources.py` → leakage-filtered chunks, gold pages, benchmark, RAG outputs (local).
2. `scripts/build_generation_plan.py` → 660 candidates (local).
3. `scripts/package_generation_inputs.py` → `colab_inputs/generation_inputs.zip` (local).
4. Notebook 01 → `scripts/generate_dataset.py` (Colab).
5. `scripts/build_dataset.py --generation-zip results/colab/generation/<zip>` → validated, split dataset (local,
   Phase C); `scripts/package_training_inputs.py` → `colab_inputs/training_inputs.zip`.
6. Notebook 02 (Colab): `evaluation/evaluate.py --system base` → `scripts/train.py` → `scripts/make_plots.py` →
   `evaluation/evaluate.py --system finetuned --adapter outputs/training/adapter` → `evaluation/score.py`.
7. Phase D (local): `evaluation/score.py --rag data/rag/rag_outputs.jsonl`, error analysis, docs.

What `scripts/train.py` does: validates the config; loads only `auto-checked` records; refuses to train if train
and validation share record ids; tokenises with the chat template and loss mask (raises on malformed
conversations; reports dropped over-long ones); loads the 4-bit base; `prepare_model_for_kbit_training` + LoRA;
trains with `transformers.Trainer`, appending every log line to `train_log.jsonl`; evaluates validation loss every
10 steps; checkpoints every 10 steps; saves the adapter + tokenizer to `outputs/training/adapter`, plus
`log_history.json`, `training_summary.json` and `run_config.json` (config, token statistics, parameter counts).

**Resume:** if `outputs/training/checkpoints/checkpoint-*` exists, training continues from the latest one
(optimizer, scheduler, RNG state). A completed run (summary + adapter present) is not trained again when the cell is
re-run. Both behaviours are tested (`tests/test_adapter_training.py`).

## 5. Local smoke path (Mac, CPU)

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/pip install -e .
.venv/bin/python scripts/make_demo_dataset.py                       # synthetic Demo Bank dataset
.venv/bin/python scripts/train.py --config configs/smoke_cpu.yaml \
    --train data/demo/demo_dataset.json --val data/demo/demo_dataset.json --out results/smoke/training
.venv/bin/python evaluation/evaluate.py --system finetuned --model-config configs/smoke_cpu.yaml \
    --adapter results/smoke/training/adapter --sets benchmark_closed_book --limit 2 --out-dir results/smoke/eval
.venv/bin/python -m pytest -q
```

The smoke model is a randomly initialised 2-layer Qwen2-architecture model with the real tokenizer; its loss stays
at ≈ 11.93 = ln(vocabulary) and its answers are meaningless. It only proves that the code runs end to end.
Tests run offline (`HF_HUB_OFFLINE=1`). Fetch the tokenizer (a few MB, no weights) into the HF cache once:

```bash
.venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-1.5B-Instruct', revision='989aa7980e4cf806f80c7fef2b1adb7bc71aa306', allow_patterns=['tokenizer*','vocab.json','merges.txt','config.json','generation_config.json'])"
```

Tokenizer-dependent tests are skipped (not failed) if it is missing.

## 6. Reading the loss curves (measured run)

* Training loss should fall quickly in the first epoch (format and phrasing are learned fast) and flatten.
* Validation loss on unseen reports should fall and then flatten; if it rises in epoch 3 while training loss keeps
  falling, the adapter is memorising — the best checkpoint is kept automatically.
* Loss is per answer token, averaged; it is not comparable across tokenizers or prompt formats.

Measured (`results/plots/loss_curve.png`, `results/training/log_history.json`): training loss 0.713 → ~0.05–0.09 in
epoch 3; validation loss 0.188 (step 10) → 0.1476 (step 30) → 0.148–0.150 (steps 40–72). The validation loss stopped
improving after ~1.25 epochs while the training loss kept falling: the expected mild over-fitting, handled by keeping
the step-30 checkpoint. A shorter schedule (≈ 2 epochs) or fewer, more diverse examples would be the next experiment.
Measured config values in use: everything in §3 unchanged (no OOM, no resume needed); trainable parameters
18,464,768; throughput 0.83 samples/s.
