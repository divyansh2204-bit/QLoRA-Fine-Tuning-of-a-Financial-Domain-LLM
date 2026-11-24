# Interview preparation — 30 technical questions

Answers refer to this project's actual choices and measured results (IMPLEMENTATION_REPORT.md §9).

### Transformers and fine-tuning

**1. What does a causal LM optimise during supervised fine-tuning?**
The mean cross-entropy of the next token over supervised positions, −(1/N)Σ log p(x_t|x_<t). Here only answer
tokens (and the closing `<|im_end|>`) are supervised; prompt tokens carry label −100.

**2. Why mask the prompt tokens?**
We want the model to learn to produce answers, not to reproduce the system prompt or memorise excerpts. Without
masking, most of the loss would come from ~800 excerpt tokens per example, drowning the ~100 answer tokens.

**3. How do you know your mask is aligned with the answer?**
The code tokenises the prompt with `add_generation_prompt=True` and the full conversation separately, asserts the
first is a prefix of the second, and raises otherwise. A test decodes the supervised tokens and checks they equal
exactly the answer plus `<|im_end|>`.

**4. What is a chat template and why does it matter?**
The exact token layout an instruct model was trained with (ChatML for Qwen: `<|im_start|>role\n…<|im_end|>`).
Training or inferring with a different layout degrades the model. Qwen also injects a default system prompt if none
is given; we always pass our own, identical in training and evaluation (tested).

**5. Why is truncation dangerous for SFT data, and what do you do instead?**
Truncating from the right cuts the answer (the supervised part); truncating the excerpt can remove the evidence the
answer depends on, teaching hallucination. Over-long conversations are dropped and counted.

**6. What does grouped-query attention change?**
Several query heads share one key/value head (Qwen2.5-1.5B: 12 Q heads, 2 KV heads). It shrinks the KV cache and
memory bandwidth at inference with little quality loss. For LoRA it means `k_proj`/`v_proj` are 1,536→256.

### Quantisation

**7. Explain NF4.**
4-bit NormalFloat: 16 levels placed at quantiles of N(0,1), applied block-wise (64 weights) with an absmax scale.
Because weights are roughly normal, each level is equally likely — optimal for that distribution.

**8. What is double quantisation?**
The per-block fp32 scales are quantised to 8 bit in blocks of 256, saving ~0.37 bits per parameter (~70 MB for a 1.5B
model, ~0.3 GB for 7B).

**9. If weights are 4-bit, in what precision are matmuls done?**
In the compute dtype: each block is de-quantised on the fly. Here fp16, because a T4 (sm_75) has no bf16.

**10. Why evaluate the baseline in 4-bit too?**
So that base vs fine-tuned differs only by the adapter. Comparing a 16-bit base with a 4-bit fine-tuned model would mix
quantisation error into the result.

### LoRA / QLoRA

**11. What is LoRA?**
Freeze W, learn ΔW = (α/r)·BA with rank r. Only A and B (r × d_in, d_out × r) are trained.

**12. Why is B initialised to zero?**
So that BA = 0 and training starts exactly at the pretrained model; tested by comparing logits before/after attaching
the adapter.

**13. What do r and α do? How did you choose them?**
r is the capacity of the update; α/r scales it. r = 16, α = 32 (scale 2): enough for format/terminology adaptation on
a few hundred examples; 18.5 M trainable parameters (1.2 %).

**14. Which modules did you target and why?**
All seven linear layers per block (q, k, v, o, gate, up, down). The QLoRA paper found attention-only LoRA under-performs;
adapting all linear layers matches full fine-tuning more closely.

**15. What exactly is QLoRA beyond "LoRA on a 4-bit model"?**
NF4 + double quantisation for the frozen base, LoRA in higher precision, gradients through de-quantised weights, and
paged 8-bit optimizers to survive memory spikes; plus gradient checkpointing in practice.

**16. Where does the GPU memory go in your training run?**
~1.3 GB 4-bit weights (+ 16-bit embedding), ~0.2 GB adapters, gradients and 8-bit Adam states, activations (reduced by
checkpointing) and the fp32 logits: 2 sequences × ≤ 2,048 tokens × 151,936 vocabulary × 4 bytes ≈ 2.5 GB — the largest
single term. Well under the T4's 15 GB.

**17. Merge the adapter or keep it separate?**
Separate. Merging into a 4-bit base would re-quantise W + ΔW and lose precision; a separate 70 MB adapter is also easy
to version, but valid only for the pinned base revision.

### Hyperparameters and training dynamics

**18. Why lr 2e-4 when full fine-tuning uses ~1e-5?**
Only small, zero-initialised matrices are learned and the update is scaled by α/r; LoRA typically needs a ~10× higher
rate. Cosine decay with 5 % warm-up avoids early instability.

**19. What does gradient accumulation do?**
Sums gradients over 8 micro-batches of 2 before each optimizer step: effective batch 16 with the memory of batch 2. The
loss scale is averaged so the update equals a true batch of 16 (up to padding effects).

**20. How do you detect over-fitting with 300–400 examples?**
Validation loss on held-out *reports* every 10 steps; the checkpoint with the lowest validation loss is kept. Also
task metrics on the internal test reports; loss alone rewards copying the teacher's phrasing.

**21. What does `max_grad_norm 0.3` protect against?**
Rare large gradients (e.g. an unusual long excerpt) producing a destructive update; 0.3 is the QLoRA paper value.

**22. How is the run reproducible?**
Pinned model revisions and library versions, seeds for selection/split/training (`seed`, `data_seed`), greedy decoding,
configs saved with outputs, environment metadata (GPU, versions) recorded. GPU non-determinism in kernels can still
cause small differences.

### Data and evaluation

**23. How do you prevent train/test leakage?**
Before generation: exclude chunks on gold pages, near-duplicates of gold pages (5-gram containment ≥ 0.5), chunks with
gold quotes, and same-bank chunks containing an answer figure or answer date (1,000 chunks removed). After generation:
the same check per record, document-level splits, and cross-split duplicate/near-duplicate removal. All tested.

**24. Why is the unit check stricter than "the number appears in the text"?**
Because "501.47" with "crore" instead of "billion" is a 100× error that a digit-only check accepts. The check requires
the same unit next to the number, or a table-level unit declaration; conversions and rounding are rejected as computed
claims.

**25. What is knowledge distillation here, and what are its risks?**
A 7B teacher writes the training answers for a 1.5B student. The student inherits the teacher's style and any error
the automatic checks cannot see (wrong direction words, wrong standalone/consolidated label, imprecise definitions).
It is disclosed, and records are only `auto-checked`.

**26. Why not use an LLM judge?**
Deterministic checks are transparent and reproducible; a judge from the same model family as the teacher/RAG generator
would add correlated bias. With 17 answerable questions, metric noise is already ±1 question (5.9 points).

**27. Why compare with the exact RAG contexts as well as closed-book?**
Closed-book mostly measures memorised knowledge, which fine-tuning on excluded facts cannot add. Giving all generators
the same retrieved evidence isolates reading ability — the behaviour the training data actually teaches.

**28. Is fine-tuning better than RAG?**
Not claimed. They solve different problems: RAG injects up-to-date facts with citations; fine-tuning shapes behaviour.
Here the comparison is also confounded by model size (1.5B vs 7B). The natural combination is a fine-tuned reader
inside a RAG pipeline. Measured: RAG (7B) 14/17 vs fine-tuned 1.5B with the same sources 9/17 — RAG ahead, confounded by size.

**29. How would you tell whether gains are format, terminology or facts?**
Format: source-line/format metrics and answer length; terminology: terminology-category scores and term usage; facts:
number match and unsupported numbers, separately for closed-book and same-context modes, plus manual error categories
(wrong year, wrong basis, wrong unit, hallucination). Measured here: gains were format (source line 0 % → 98 %)
and abstention (0/3 → 3/3; invented-number answers 17 → 5), not facts (0/17 → 0/17 closed-book, 9/17 → 9/17 with sources).

**30. What would you do next with more budget?**
Human verification of the benchmark and of a sample of training data; more questions (17 answerable is small); a 7B
student for a size-matched RAG comparison; fine-tuned model as the RAG generator; DPO on abstention/unit errors.

### Bonus — questions about this run's results

**31. Your validation loss bottomed at step 30 of 72. What does that tell you and what did you do?**
After ~1.25 epochs the model had learned the answer format; further steps lowered training loss (to ~0.05–0.09) but not
validation loss (0.148 → 0.150): mild over-fitting to the training reports' wording. `load_best_model_at_end` kept the
step-30 adapter; a 2-epoch schedule would save about a third of the compute.

**32. Fine-tuning added a new failure mode. Which one, and how would you fix it?**
Closed-book, the fine-tuned model appends an invented "Source: …" line to wrong answers, because every training answer
had a source line and no training example was closed-book. Fixes: closed-book training examples whose correct output is
a refusal (or no source line), or generating the source line programmatically from retrieved metadata at inference.
