"""LoRA adapter mechanics on a tiny randomly-initialised Qwen2 model (CPU, no download, seconds)."""
import copy
import importlib.util
import json
import subprocess
import sys

import pytest
import torch

from conftest import ROOT
from finllm.io_utils import load_yaml
from finllm.tokenization import PaddingCollator, tokenize_records
from finllm.training import attach_lora, last_checkpoint, train

SMOKE = load_yaml(ROOT / "configs/smoke_cpu.yaml")


def _tiny(tok):
    spec = importlib.util.spec_from_file_location("train_script", ROOT / "scripts/train.py")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT / "scripts"))
    spec.loader.exec_module(mod)
    return mod.build_tiny_model(tok, SMOKE["model"]["tiny"])


@pytest.fixture
def tiny(qwen_tokenizer):
    return _tiny(qwen_tokenizer)


def test_only_lora_parameters_are_trainable(tiny):
    pm, rep = attach_lora(tiny, copy.deepcopy(SMOKE))
    names = [n for n, p in pm.named_parameters() if p.requires_grad]
    assert names and all("lora_" in n for n in names)
    assert any("q_proj" in n for n in names) and any("v_proj" in n for n in names)
    assert not any(m in n for n in names for m in ("k_proj", "o_proj", "mlp"))
    assert 0 < rep["trainable_fraction"] < 0.01


def test_lora_b_is_zero_initialised_so_adapter_starts_as_identity(qwen_tokenizer, tiny):
    x = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        before = tiny(x).logits.clone()
    pm, _ = attach_lora(tiny, copy.deepcopy(SMOKE))
    with torch.no_grad():
        after = pm(x).logits
    assert torch.allclose(before, after, atol=1e-6)


@pytest.mark.slow
def test_train_save_load_roundtrip_and_resume(qwen_tokenizer, demo, tmp_path):
    cfg = copy.deepcopy(SMOKE)
    feats, _ = tokenize_records(qwen_tokenizer, demo, 2048)
    pm, _ = attach_lora(_tiny(qwen_tokenizer), cfg)
    init = {n: p.detach().clone() for n, p in pm.named_parameters() if "lora_B" in n}
    summary = train(pm, qwen_tokenizer, cfg, feats, feats[:4], tmp_path)
    assert summary["global_step"] == cfg["training"]["max_steps"]
    changed = [n for n, p in pm.named_parameters() if "lora_B" in n and not torch.equal(p.detach(), init[n])]
    assert changed, "optimizer did not update the adapter"
    hist = [json.loads(l) for l in (tmp_path / "train_log.jsonl").read_text().splitlines()]
    assert any("loss" in h for h in hist) and any("eval_loss" in h for h in hist)
    # reload: base + saved adapter reproduces the trained model's logits
    from peft import PeftModel
    reloaded = PeftModel.from_pretrained(_tiny(qwen_tokenizer), str(tmp_path / "adapter")).eval()
    pm.eval()
    batch = PaddingCollator(qwen_tokenizer.pad_token_id)(feats[:2])
    with torch.no_grad():
        a = pm(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
        b = reloaded(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    assert torch.allclose(a, b, atol=1e-5)
    # re-running a finished run is a no-op (idempotent notebook cell)
    pm2, _ = attach_lora(_tiny(qwen_tokenizer), cfg)
    assert train(pm2, qwen_tokenizer, cfg, feats, feats[:4], tmp_path)["skipped_already_complete"]


@pytest.mark.slow
def test_interrupted_run_resumes_from_last_checkpoint(qwen_tokenizer, demo, tmp_path):
    import shutil
    cfg = copy.deepcopy(SMOKE)
    cfg["training"].pop("max_steps")
    cfg["training"]["num_train_epochs"] = 1              # 10 examples / batch 2 = 5 steps; checkpoints at 2, 4, 5
    feats, _ = tokenize_records(qwen_tokenizer, demo, 2048)
    pm, _ = attach_lora(_tiny(qwen_tokenizer), cfg)
    train(pm, qwen_tokenizer, cfg, feats, feats[:2], tmp_path)
    # simulate a disconnect after step 4: final checkpoint, adapter and summary never written
    shutil.rmtree(tmp_path / "checkpoints" / "checkpoint-5")
    shutil.rmtree(tmp_path / "adapter")
    (tmp_path / "training_summary.json").unlink()
    assert last_checkpoint(tmp_path / "checkpoints").endswith("checkpoint-4")
    pm2, _ = attach_lora(_tiny(qwen_tokenizer), cfg)
    s = train(pm2, qwen_tokenizer, cfg, feats, feats[:2], tmp_path)
    assert s["resumed_from"].endswith("checkpoint-4") and s["global_step"] == 5
    assert (tmp_path / "adapter" / "adapter_config.json").exists()


@pytest.mark.slow
def test_train_script_cli_smoke(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "scripts/train.py"), "--config", str(ROOT / "configs/smoke_cpu.yaml"),
                        "--train", str(ROOT / "data/demo/demo_dataset.json"), "--val",
                        str(ROOT / "data/demo/demo_dataset.json"), "--out", str(tmp_path)],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    assert (tmp_path / "adapter" / "adapter_config.json").exists()
    assert (tmp_path / "run_config.json").exists() and (tmp_path / "training_summary.json").exists()
