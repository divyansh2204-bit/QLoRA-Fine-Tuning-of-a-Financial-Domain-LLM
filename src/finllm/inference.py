"""Model loading and deterministic batched generation (shared by teacher generation, baseline and fine-tuned eval).

Loading paths:
* GPU (Colab T4): 4-bit NF4 quantised base model via BitsAndBytes, optional LoRA adapter on top.
* CPU / Apple MPS (local smoke tests): full-precision model, no quantisation (bitsandbytes 4-bit kernels need CUDA).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import torch


@dataclass
class GenerationSettings:
    max_new_tokens: int = 256
    do_sample: bool = False          # greedy decoding => deterministic for a given model, input and hardware
    repetition_penalty: float = 1.0  # NOT the Qwen default (1.1): identical, neutral setting for every system
    batch_size: int = 4

    def to_generate_kwargs(self, tokenizer) -> dict[str, Any]:
        from transformers import GenerationConfig
        eos = [tokenizer.eos_token_id]
        vocab = tokenizer.get_vocab()
        for t in ("<|im_end|>", "<|endoftext|>"):
            tid = vocab.get(t)
            if tid is not None and tid not in eos:
                eos.append(tid)
        # A fresh GenerationConfig so that the checkpoint's sampling defaults (temperature/top_p/top_k) are not used
        gc = GenerationConfig(max_new_tokens=self.max_new_tokens, do_sample=self.do_sample,
                              repetition_penalty=self.repetition_penalty, eos_token_id=eos,
                              pad_token_id=tokenizer.pad_token_id)
        return {"generation_config": gc}


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def bnb_config(quant: dict[str, Any]):
    from transformers import BitsAndBytesConfig
    dt = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[quant.get(
        "compute_dtype", "float16")]
    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type=quant.get("quant_type", "nf4"),
                              bnb_4bit_use_double_quant=bool(quant.get("double_quant", True)),
                              bnb_4bit_compute_dtype=dt)


def load_tokenizer(name: str, revision: str | None = None, padding_side: str = "left"):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = padding_side
    return tok


def load_model(name: str, revision: str | None = None, *, quantization: dict[str, Any] | None = None,
               adapter_path: str | None = None, device: str | None = None, dtype: str = "float16"):
    """Load a causal LM (4-bit if `quantization.load_in_4bit` and CUDA is available) and optional LoRA adapter."""
    from transformers import AutoModelForCausalLM
    device = device or pick_device()
    kwargs: dict[str, Any] = {"revision": revision}
    if quantization and quantization.get("load_in_4bit"):
        if device != "cuda":
            raise RuntimeError("4-bit loading needs a CUDA GPU (bitsandbytes); use the CPU smoke config locally.")
        kwargs.update(quantization_config=bnb_config(quantization), device_map={"": 0},
                      dtype=getattr(torch, quantization.get("compute_dtype", "float16")))
    else:
        kwargs["dtype"] = torch.float32 if device == "cpu" else getattr(torch, dtype)
    model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
    if not (quantization and quantization.get("load_in_4bit")):
        model.to(device)
    if adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model


@dataclass
class GenerationResult:
    text: str
    n_input_tokens: int
    n_output_tokens: int
    truncated: bool          # stopped by max_new_tokens rather than an end-of-turn token
    latency_s: float         # wall time of the batch divided by batch size (batched latency, see docs)
    batch_latency_s: float
    extra: dict = field(default_factory=dict)


@torch.inference_mode()
def generate_batch(model, tokenizer, batch_messages: list[list[dict[str, str]]],
                   settings: GenerationSettings) -> list[GenerationResult]:
    """Greedy-generate one assistant turn for each conversation (left padding, chat template)."""
    if tokenizer.padding_side != "left":
        raise ValueError("generation needs tokenizer.padding_side == 'left'")
    prompts = [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in batch_messages]
    enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
    dev = next(model.parameters()).device
    enc = {k: v.to(dev) for k, v in enc.items()}
    kw = settings.to_generate_kwargs(tokenizer)
    eos = set(kw["generation_config"].eos_token_id)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = model.generate(**enc, **kw)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    in_len = enc["input_ids"].shape[1]
    results = []
    for i in range(len(prompts)):
        gen = out[i, in_len:].tolist()
        n_in = int(enc["attention_mask"][i].sum())
        # strip padding / eos at the end
        stop = next((j for j, t in enumerate(gen) if t in eos), None)
        content = gen if stop is None else gen[:stop]
        text = tokenizer.decode(content, skip_special_tokens=True).strip()
        results.append(GenerationResult(text, n_in, len(content), stop is None and len(gen) >= settings.max_new_tokens,
                                        dt / len(prompts), dt))
    return results
