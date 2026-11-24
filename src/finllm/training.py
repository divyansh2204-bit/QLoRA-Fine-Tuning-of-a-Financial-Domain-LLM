"""QLoRA training: config validation, LoRA setup, HF Trainer with checkpointing/resume and loss logging."""
from __future__ import annotations

import inspect
import json
import math
import time
from pathlib import Path
from typing import Any

import torch

from .io_utils import append_jsonl, write_json

VALID_OPTIMIZERS = {"paged_adamw_8bit", "paged_adamw_32bit", "adamw_torch", "adamw_torch_fused", "adamw_8bit"}
VALID_SCHEDULERS = {"linear", "cosine", "constant", "constant_with_warmup"}
QWEN2_LINEAR_MODULES = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}


class ConfigError(ValueError):
    pass


def validate_train_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Fail early on inconsistent settings (cheap to test locally, expensive to discover in Colab)."""
    for sec in ("model", "lora", "training"):
        if sec not in cfg:
            raise ConfigError(f"missing section '{sec}'")
    lo, tr, q = cfg["lora"], cfg["training"], cfg.get("quantization") or {}
    if not (isinstance(lo.get("r"), int) and lo["r"] > 0):
        raise ConfigError("lora.r must be a positive int")
    if not (lo.get("alpha", 0) > 0):
        raise ConfigError("lora.alpha must be > 0")
    if not (0.0 <= float(lo.get("dropout", 0)) < 1.0):
        raise ConfigError("lora.dropout must be in [0, 1)")
    tm = lo.get("target_modules")
    if not tm or not isinstance(tm, list):
        raise ConfigError("lora.target_modules must be a non-empty list")
    if cfg["model"].get("family", "qwen2") == "qwen2" and not set(tm) <= QWEN2_LINEAR_MODULES:
        raise ConfigError(f"unknown target modules for Qwen2: {sorted(set(tm) - QWEN2_LINEAR_MODULES)}")
    if not (0 < float(tr["learning_rate"]) < 1e-2):
        raise ConfigError("training.learning_rate out of range")
    for k in ("num_train_epochs", "per_device_train_batch_size", "gradient_accumulation_steps", "max_seq_length"):
        if not (float(tr.get(k, 0)) > 0):
            raise ConfigError(f"training.{k} must be > 0")
    if tr.get("optim") not in VALID_OPTIMIZERS:
        raise ConfigError(f"training.optim must be one of {sorted(VALID_OPTIMIZERS)}")
    if tr.get("lr_scheduler_type", "linear") not in VALID_SCHEDULERS:
        raise ConfigError("unknown lr_scheduler_type")
    if not (0 <= float(tr.get("warmup_ratio", 0)) < 1):
        raise ConfigError("warmup_ratio must be in [0, 1)")
    if tr.get("fp16") and tr.get("bf16"):
        raise ConfigError("fp16 and bf16 are mutually exclusive")
    if q.get("load_in_4bit"):
        if q.get("quant_type") not in ("nf4", "fp4"):
            raise ConfigError("quantization.quant_type must be nf4 or fp4")
        if q.get("compute_dtype") == "bfloat16" and tr.get("fp16"):
            raise ConfigError("bf16 compute dtype with fp16 training is inconsistent")
    if "seed" not in tr:
        raise ConfigError("training.seed is required (reproducibility)")
    return cfg


def build_lora_config(lora: dict[str, Any]):
    from peft import LoraConfig, TaskType
    return LoraConfig(r=int(lora["r"]), lora_alpha=int(lora["alpha"]), lora_dropout=float(lora["dropout"]),
                      target_modules=list(lora["target_modules"]), bias=lora.get("bias", "none"),
                      task_type=TaskType.CAUSAL_LM)


def attach_lora(model, cfg: dict[str, Any]):
    """prepare_model_for_kbit_training (if 4-bit) + LoRA adapters. Returns (peft_model, param_report)."""
    from peft import get_peft_model, prepare_model_for_kbit_training
    tr = cfg["training"]
    if (cfg.get("quantization") or {}).get("load_in_4bit"):
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=bool(tr.get("gradient_checkpointing", True)),
            gradient_checkpointing_kwargs={"use_reentrant": False})
    elif tr.get("gradient_checkpointing"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model.config.use_cache = False
    pm = get_peft_model(model, build_lora_config(cfg["lora"]))
    trainable = sum(p.numel() for p in pm.parameters() if p.requires_grad)
    total = sum(p.numel() for p in pm.parameters())
    return pm, {"trainable_params": trainable, "total_params_as_stored": total,
                "trainable_fraction": trainable / total if total else math.nan}


def make_training_arguments(cfg: dict[str, Any], output_dir: str | Path, has_eval: bool):
    from transformers import TrainingArguments
    tr = cfg["training"]
    kw = {
        "output_dir": str(output_dir),
        "num_train_epochs": float(tr["num_train_epochs"]),
        "max_steps": int(tr.get("max_steps", -1)),
        "learning_rate": float(tr["learning_rate"]),
        "per_device_train_batch_size": int(tr["per_device_train_batch_size"]),
        "per_device_eval_batch_size": int(tr.get("per_device_eval_batch_size", tr["per_device_train_batch_size"])),
        "gradient_accumulation_steps": int(tr["gradient_accumulation_steps"]),
        "lr_scheduler_type": tr.get("lr_scheduler_type", "cosine"),
        "warmup_steps": float(tr.get("warmup_ratio", 0.0)),        # float in [0,1) = ratio in transformers 5
        "weight_decay": float(tr.get("weight_decay", 0.0)),
        "max_grad_norm": float(tr.get("max_grad_norm", 1.0)),
        "optim": tr["optim"],
        "fp16": bool(tr.get("fp16", False)),
        "bf16": bool(tr.get("bf16", False)),
        "gradient_checkpointing": False,   # handled in attach_lora (kbit preparation)
        "logging_steps": int(tr.get("logging_steps", 5)),
        "logging_first_step": True,
        "eval_strategy": "steps" if has_eval else "no",
        "eval_steps": int(tr.get("eval_steps", 10)),
        "save_strategy": "steps",
        "save_steps": int(tr.get("save_steps", 10)),
        "save_total_limit": int(tr.get("save_total_limit", 3)),
        "load_best_model_at_end": bool(tr.get("load_best_model_at_end", False)) and has_eval,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "report_to": "none",
        "seed": int(tr["seed"]),
        "data_seed": int(tr["seed"]),
        "remove_unused_columns": False,
        "dataloader_num_workers": 0,
        "use_cpu": bool(tr.get("use_cpu", False)),
        "disable_tqdm": False,
    }
    params = set(inspect.signature(TrainingArguments.__init__).parameters)
    dropped = sorted(k for k in kw if k not in params)
    if dropped:
        print(f"[training] TrainingArguments does not accept {dropped}; ignoring them")
    return TrainingArguments(**{k: v for k, v in kw.items() if k in params})


class _ListDataset(torch.utils.data.Dataset):
    def __init__(self, feats):
        self.feats = feats

    def __len__(self):
        return len(self.feats)

    def __getitem__(self, i):
        return self.feats[i]


def make_log_callback(log_path: str | Path):
    from transformers import TrainerCallback

    class JsonlLogCallback(TrainerCallback):
        """Appends every Trainer log (train loss, eval loss, lr, grad norm) to a JSONL file as it happens."""

        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs:
                append_jsonl(log_path, [{"step": state.global_step, "epoch": state.epoch,
                                         "time": time.time(), **logs}])

    return JsonlLogCallback()


def last_checkpoint(output_dir: str | Path) -> str | None:
    from transformers.trainer_utils import get_last_checkpoint
    p = Path(output_dir)
    return get_last_checkpoint(str(p)) if p.is_dir() else None


def train(model, tokenizer, cfg: dict[str, Any], train_feats, eval_feats, output_dir: str | Path, *,
          resume: bool = True) -> dict[str, Any]:
    """Run training. Checkpoints go to output_dir/checkpoints, adapter to output_dir/adapter."""
    from transformers import Trainer, set_seed
    from .tokenization import PaddingCollator
    out = Path(output_dir)
    ckpt_dir = out / "checkpoints"
    done = out / "training_summary.json"
    if resume and done.exists() and (out / "adapter" / "adapter_config.json").exists():
        # A finished run: re-running the notebook cell must not train further (idempotent)
        summary = json.loads(done.read_text())
        print(f"[training] run already complete (global_step {summary.get('global_step')}); not training again. "
              f"Delete {done} to retrain.")
        return {**summary, "skipped_already_complete": True}
    set_seed(int(cfg["training"]["seed"]))
    args = make_training_arguments(cfg, ckpt_dir, has_eval=bool(eval_feats))
    trainer = Trainer(model=model, args=args, train_dataset=_ListDataset(train_feats),
                      eval_dataset=_ListDataset(eval_feats) if eval_feats else None,
                      data_collator=PaddingCollator(tokenizer.pad_token_id),
                      callbacks=[make_log_callback(out / "train_log.jsonl")])
    resume_from = last_checkpoint(ckpt_dir) if resume else None
    if resume_from:
        print(f"[training] resuming from {resume_from}")
    t0 = time.time()
    result = trainer.train(resume_from_checkpoint=resume_from)
    secs = time.time() - t0
    final_eval = trainer.evaluate() if eval_feats else {}
    adapter_dir = out / "adapter"
    trainer.model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    hist = trainer.state.log_history
    write_json(out / "log_history.json", hist)
    summary = {
        "train_runtime_s_this_session": round(secs, 1), "resumed_from": resume_from,
        "global_step": trainer.state.global_step, "train_metrics": result.metrics, "final_eval": final_eval,
        "best_checkpoint": trainer.state.best_model_checkpoint, "best_metric": trainer.state.best_metric,
        "n_train": len(train_feats), "n_eval": len(eval_feats or []), "adapter_dir": str(adapter_dir),
        "max_memory_allocated_gb": (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else None,
    }
    write_json(out / "training_summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("global_step", "final_eval", "best_metric")}, default=str))
    return summary
