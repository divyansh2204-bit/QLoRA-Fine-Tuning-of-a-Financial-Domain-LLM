# QLoRA concepts, from first principles

This document explains the ideas the project relies on, with the concrete numbers of this project's model
(Qwen2.5-1.5B-Instruct) wherever possible.

## 1. The transformer language model

A causal language model assigns a probability to the next token given all previous tokens:
p(x_t | x_1 … x_{t-1}). Text is split into **tokens** by a tokenizer (Qwen2.5: byte-level BPE, vocabulary 151,936;
"₹80,032 crore" is several tokens). Each token id is mapped to a vector (embedding, size 1,536 for Qwen2.5-1.5B).

The model is a stack of 28 identical **decoder blocks**. Each block has:

* **Self-attention.** Every position computes a query, key and value vector with linear projections
  `q_proj, k_proj, v_proj`; attention weights are softmax(QKᵀ/√d) with a causal mask (a token can only look at
  earlier tokens), the weighted values are mixed and projected back by `o_proj`. Qwen2.5-1.5B uses 12 query heads
  but only 2 key/value heads (**grouped-query attention**), which shrinks the KV cache used during generation.
  Positions are encoded with rotary embeddings (RoPE).
* **MLP** (SwiGLU): `down_proj(silu(gate_proj(x)) * up_proj(x))`, hidden size 8,960.
* RMSNorm and residual connections around both.

The final hidden state is multiplied by the output embedding (`lm_head`, tied to the input embedding in this
model) to give one logit per vocabulary entry. "Instruct" models were further trained (SFT + preference
optimisation) to follow a **chat template**; Qwen2.5 uses ChatML:

```
<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n{answer}<|im_end|>\n
```

Fine-tuning must use exactly the template the model was trained with, and the same template at inference.

## 2. Training loss

Supervised fine-tuning minimises the **cross-entropy** of the correct next token:
L = −(1/N) Σ log p(x_t | x_<t), summed over the supervised positions. A loss of ln(151,936) ≈ 11.93 means "uniform
guess over the vocabulary" (this is exactly what the local smoke test with a random tiny model shows); a pretrained
instruct model starts far lower (typically ~1–2 on in-domain answers) and fine-tuning lowers it further.

**Loss masking.** We only want the model to learn to *produce answers*, not to reproduce the system prompt,
the excerpt or the question. Positions belonging to the prompt get label −100, which PyTorch's cross-entropy
ignores. In this project (`src/finllm/tokenization.py`):

* `prompt_ids = template(system, user, add_generation_prompt=True)` and `full_ids = template(system, user, answer)`;
* the code **checks** that `full_ids` starts with `prompt_ids` (else the masking would be misaligned) and raises
  `ConversationFormatError` — it never trains silently on a malformed conversation;
* the answer tokens and the closing `<|im_end|>` are supervised (so the model learns to stop); the template's
  trailing newline is masked;
* over-long conversations are dropped and reported, not truncated (truncation would cut the answer).

**Training vs validation loss.** Training loss is measured on batches the optimizer is learning from; validation
loss on held-out reports (document-level split). Validation loss rising while training loss falls is
over-fitting; with ~300–400 examples and 3 epochs this is a real risk, which is why the best checkpoint by
validation loss is kept (`load_best_model_at_end`). A lower loss does **not** prove better factual accuracy: the
loss rewards copying the teacher's wording, so task metrics are evaluated separately.

## 3. Quantisation

Weights are normally stored in 16-bit floating point (fp16/bf16: 2 bytes per parameter). Quantisation stores
them with fewer bits.

* **Block-wise absmax quantisation:** split a weight tensor into blocks (64 values); store per block a scale
  (the absolute maximum) and, per value, a small integer index; de-quantise as index → level × scale.
* **NF4 (4-bit NormalFloat):** the 16 levels are quantiles of a standard normal distribution instead of being
  evenly spaced. Trained weights are roughly normally distributed, so each level is used about equally often —
  information-theoretically optimal for normal data.
* **Double quantisation:** the per-block fp32 scales are themselves quantised to 8 bits (blocks of 256),
  saving ~0.37 bits per parameter.
* **Compute dtype:** matrix multiplications are not done in 4 bit. Each weight block is de-quantised on the fly to
  the compute dtype (fp16 here, because a T4 — compute capability 7.5 — has no bf16 support) and multiplied.

Memory for Qwen2.5-1.5B (1.54 B parameters): fp16 ≈ 3.1 GB; NF4 ≈ 0.5 bytes/param for the linear layers plus the
embedding kept in 16-bit (151,936 × 1,536 × 2 bytes ≈ 0.47 GB) → about 1.2–1.4 GB. For the 7B teacher: ≈ 15 GB in
fp16 vs ≈ 5.5 GB in NF4 — this is what makes it fit a 16 GB T4.

Quantisation error: 4-bit weights are an approximation, so a 4-bit model is slightly worse than its fp16
original. In this project the **baseline is evaluated in the same 4-bit form** as the fine-tuned model, so the
comparison isolates the effect of the adapter, not of quantisation.

## 4. LoRA (Low-Rank Adaptation)

Full fine-tuning updates every weight matrix W (d_out × d_in). LoRA freezes W and learns a low-rank update:

  h = W x + (α / r) · B A x,  with A ∈ ℝ^{r × d_in}, B ∈ ℝ^{d_out × r}, r ≪ d.

* **Rank r** (16 here) limits the update to an r-dimensional subspace. The hypothesis (supported empirically) is
  that the change needed to adapt a pretrained model to a task has low intrinsic rank.
* **Initialisation:** A is random, **B is zero**, so at step 0 the adapter is the identity — training starts from
  exactly the pretrained model (tested in `tests/test_adapter_training.py`).
* **Scaling α / r** (32 / 16 = 2) sets the update's magnitude independently of r; changing r with fixed α/r keeps
  the learning-rate behaviour similar.
* **Dropout** on the adapter input (0.05) regularises the small dataset.
* **Target modules:** which linear layers get adapters. Here all seven (`q,k,v,o,gate,up,down`): the QLoRA paper
  found that adapting all linear layers is needed to match full fine-tuning quality.

Parameter count for this project's config (per layer, r = 16; d_model 1,536, KV dim 256, MLP 8,960):
q 49,152 + k 28,672 + v 28,672 + o 49,152 + gate/up/down 3 × 167,936 = 659,456; × 28 layers ≈ **18.5 M trainable
parameters ≈ 1.2 % of 1.54 B**. Stored in fp32 that is ~74 MB — the size of the adapter file.

## 5. Adapters

The trained A and B matrices are saved separately from the base model (`adapter_model.safetensors` +
`adapter_config.json`). At inference the base model is loaded and the adapter attached (`PeftModel.from_pretrained`);
it can also be merged into W (W' = W + (α/r)BA) for a 16-bit model — but merging into a 4-bit model would re-quantise,
so this project keeps adapters separate. Several adapters can share one base model, and a 70 MB adapter is easy to
version, but it is only valid for the exact base model revision it was trained on (pinned in the config).

## 6. QLoRA

QLoRA (Dettmers et al., 2023) = LoRA adapters trained **through a frozen 4-bit NF4 base model**:

1. base weights in NF4 with double quantisation (frozen, never updated);
2. forward pass: de-quantise each block to fp16 and compute; LoRA path in higher precision;
3. backward pass: gradients flow through the de-quantised weights to the adapters only;
4. **paged optimizers**: optimizer states live in unified memory and are paged to CPU RAM on memory spikes
   (`paged_adamw_8bit`, which also stores Adam's two moments in 8 bit);
5. **gradient checkpointing**: activations are recomputed in the backward pass instead of stored, trading ~30 %
   more compute for much less memory.

`prepare_model_for_kbit_training` (PEFT) casts layer norms to fp32, enables input gradients and gradient
checkpointing. Memory on the T4 for this project: weights ~1.3 GB + adapters/gradients/optimizer ~0.2 GB +
activations and the fp32 logits of 2 × ≤ 2,048 tokens × 151,936 vocabulary (the largest single term, ~2–3 GB) —
comfortably under 15 GB.

## 7. Hyperparameters (values in `configs/qlora_t4.yaml`, reasons in TRAINING_GUIDE.md)

* **Learning rate** 2e-4: LoRA tolerates ~10× higher rates than full fine-tuning because only small matrices
  starting from zero are learned. **Scheduler** cosine with 5 % linear warm-up.
* **Epochs** 3: few examples; more passes risk memorising the teacher's phrasing.
* **Batch size / gradient accumulation** 2 × 8 = 16 sequences per optimizer step: the T4 fits 2 sequences; 8
  micro-batches are accumulated before each update.
* **Max sequence length** 2,048 tokens (excerpts are ~600–900 tokens; teacher prompts measured mean 1,043,
  max 1,248 tokens with the Qwen tokenizer).
* **Gradient clipping** 0.3 (QLoRA paper) limits the update size of rare large gradients.
* **Seed** 42 for data order, dropout and LoRA initialisation; data split and candidate selection are seeded too.

## 8. Evaluating a fine-tuned model

* **Hold out by document**, not by example: examples from the same report share wording and figures.
* **Compare like with like**: same prompts, same decoding (greedy), same quantisation for base and fine-tuned.
* **Task metrics over loss**: exact figures with units, abstention when the answer is unavailable, unsupported
  numbers, format — computed deterministically (EVALUATION_METHODOLOGY.md).
* **Separate what improved**: format (source line, concise style), terminology, or facts. A 1.5B model trained on
  ~400 excerpts — which by construction exclude every benchmark answer — cannot have *learned* the benchmark
  facts; closed-book factual gains are therefore not expected, and any that appear must be explained.
* **Fine-tuning ≠ RAG**: fine-tuning changes behaviour; retrieval supplies facts at question time. They are
  complementary, and the comparison here is confounded by model size (1.5B vs 7B).
