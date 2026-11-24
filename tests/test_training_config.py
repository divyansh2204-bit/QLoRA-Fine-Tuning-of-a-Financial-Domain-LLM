import copy

import pytest

from conftest import ROOT
from finllm.io_utils import load_yaml
from finllm.training import ConfigError, build_lora_config, make_training_arguments, validate_train_config

T4 = load_yaml(ROOT / "configs/qlora_t4.yaml")
SMOKE = load_yaml(ROOT / "configs/smoke_cpu.yaml")


def test_shipped_configs_are_valid():
    validate_train_config(copy.deepcopy(T4))
    validate_train_config(copy.deepcopy(SMOKE))


def test_t4_config_matches_hardware_and_plan():
    q, tr, lo = T4["quantization"], T4["training"], T4["lora"]
    assert q["load_in_4bit"] and q["quant_type"] == "nf4" and q["double_quant"]
    assert q["compute_dtype"] == "float16" and tr["fp16"] and not tr["bf16"]      # T4: no bf16
    assert tr["optim"] == "paged_adamw_8bit" and tr["gradient_checkpointing"]
    assert lo["alpha"] / lo["r"] == 2
    assert set(lo["target_modules"]) == {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    assert T4["model"]["name"] == "Qwen/Qwen2.5-1.5B-Instruct" and len(T4["model"]["revision"]) == 40
    eff = tr["per_device_train_batch_size"] * tr["gradient_accumulation_steps"]
    assert eff == 16


@pytest.mark.parametrize("path,value", [
    (("lora", "r"), 0), (("lora", "alpha"), 0), (("lora", "dropout"), 1.0),
    (("lora", "target_modules"), ["not_a_module"]), (("lora", "target_modules"), []),
    (("training", "learning_rate"), 0.5), (("training", "optim"), "sgd_magic"),
    (("training", "warmup_ratio"), 1.5), (("training", "gradient_accumulation_steps"), 0),
    (("quantization", "quant_type"), "int3"),
])
def test_invalid_values_rejected(path, value):
    cfg = copy.deepcopy(T4)
    cfg[path[0]][path[1]] = value
    with pytest.raises(ConfigError):
        validate_train_config(cfg)


def test_fp16_and_bf16_exclusive_and_seed_required():
    cfg = copy.deepcopy(T4)
    cfg["training"]["bf16"] = True
    with pytest.raises(ConfigError):
        validate_train_config(cfg)
    cfg = copy.deepcopy(T4)
    del cfg["training"]["seed"]
    with pytest.raises(ConfigError):
        validate_train_config(cfg)


def test_lora_config_object():
    lc = build_lora_config(T4["lora"])
    assert lc.r == 16 and lc.lora_alpha == 32 and lc.lora_dropout == 0.05
    assert set(lc.target_modules) == set(T4["lora"]["target_modules"]) and lc.bias == "none"
    assert str(lc.task_type).endswith("CAUSAL_LM")


def test_training_arguments_built_from_config(tmp_path):
    cfg = copy.deepcopy(T4)
    cfg["training"]["optim"] = "adamw_torch"        # paged 8-bit optimizer needs CUDA bitsandbytes at init
    cfg["training"]["fp16"] = False                 # fp16 needs a GPU
    cfg["training"]["use_cpu"] = True
    a = make_training_arguments(cfg, tmp_path, has_eval=True)
    assert a.learning_rate == 2e-4 and a.gradient_accumulation_steps == 8 and a.per_device_train_batch_size == 2
    assert a.lr_scheduler_type.value == "cosine" and a.warmup_steps == 0.05 and a.max_grad_norm == 0.3
    assert a.seed == 42 and a.eval_strategy.value == "steps" and a.save_total_limit == 3
    assert a.load_best_model_at_end and a.metric_for_best_model == "eval_loss" and not a.remove_unused_columns


def test_bnb_config_object():
    from finllm.inference import bnb_config
    import torch
    b = bnb_config(T4["quantization"])
    assert b.load_in_4bit and b.bnb_4bit_quant_type == "nf4" and b.bnb_4bit_use_double_quant
    assert b.bnb_4bit_compute_dtype == torch.float16
