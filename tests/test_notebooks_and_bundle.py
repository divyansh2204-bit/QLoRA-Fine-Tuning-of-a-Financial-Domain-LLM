"""Colab notebooks and the generation bundle: structure, single-zip input, GPU stop, resume, and that the
bundle runs on its own (imports + generation loop with a mocked model + preliminary checks)."""
import json
import subprocess
import sys
import zipfile

import nbformat
import pytest

from conftest import ROOT

NB1 = ROOT / "notebooks/01_generate_dataset_colab.ipynb"
NB2 = ROOT / "notebooks/02_train_qlora_colab.ipynb"
GEN_ZIP = ROOT / "colab_inputs/generation_inputs.zip"


def _code(nb):
    return "\n".join(c.source for c in nbformat.read(nb, 4).cells if c.cell_type == "code")


@pytest.mark.parametrize("nb,zipname,outprefix", [(NB1, "generation_inputs.zip", "generation_outputs"),
                                                  (NB2, "training_inputs.zip", "training_outputs")])
def test_notebook_contract(nb, zipname, outprefix):
    nbformat.validate(nbformat.read(nb, 4))
    src = _code(nb)
    assert "torch.cuda.is_available()" in src and "raise RuntimeError" in src          # stops without GPU
    assert f"/content/{zipname}" in src                                                  # ONE uploaded zip
    assert "pip install -q -r requirements-colab.txt" in src                            # pinned deps
    assert f'"{outprefix}"' in src and "package_outputs" in src                          # ONE output zip
    for banned in ("drive.mount", "google.colab import drive", "notebook_login", "HF_TOKEN", "userdata.get"):
        assert banned not in src
    nbm = nbformat.read(nb, 4).metadata
    assert nbm["accelerator"] == "GPU"


def test_notebook2_order_baseline_train_finetuned():
    src = _code(NB2)
    i_base = src.index("--system base")
    i_train = src.index("scripts/train.py")
    i_ft = src.index("--system finetuned")
    i_plot = src.index("make_plots.py")
    assert i_base < i_train < i_plot < i_ft
    assert 'exclude_dirs=("checkpoints",)' in src


def test_pinned_requirements():
    req = (ROOT / "requirements-colab.txt").read_text().splitlines()
    pins = [l.split("#")[0].strip() for l in req if l.strip() and not l.startswith("#")]
    assert pins and all("==" in p for p in pins)
    assert not any(p.startswith("torch==") for p in pins)


@pytest.mark.realdata
@pytest.mark.skipif(not GEN_ZIP.exists(), reason="run scripts/package_generation_inputs.py first")
def test_generation_bundle_is_self_contained(tmp_path):
    with zipfile.ZipFile(GEN_ZIP) as z:
        names = z.namelist()
        assert not any(n.startswith("/") or ".." in n for n in names)
        z.extractall(tmp_path)
    for need in ["MANIFEST.json", "requirements-colab.txt", "configs/generation.yaml", "scripts/generate_dataset.py",
                 "data/generation/generation_plan.jsonl", "src/finllm/generation.py", "src/finllm/validation.py"]:
        assert need in names, need
    assert not any("__pycache__" in n or n.endswith((".safetensors", ".bin", ".pt")) for n in names)
    m = json.loads((tmp_path / "MANIFEST.json").read_text())
    plan_lines = (tmp_path / "data/generation/generation_plan.jsonl").read_text().splitlines()
    assert m["plan_items"] == len(plan_lines) >= 600
    # run the bundle's own code in a fresh interpreter, isolated from this checkout
    code = r'''
import json, sys
sys.path.insert(0, "src")
from dataclasses import dataclass
from finllm.generation import run_generation
from finllm.io_utils import read_jsonl
from finllm.validation import build_record, validate_record
plan = read_jsonl("data/generation/generation_plan.jsonl")[:6]
@dataclass
class R:
    text: str; n_input_tokens: int = 1; n_output_tokens: int = 1; truncated: bool = False; batch_latency_s: float = 0.0
fake = lambda msgs, mnt: [R(json.dumps({"instruction": "What did the bank report in FY2023-24?", "response": "x" * 30})) for _ in msgs]
run_generation(plan, "outputs/generation/raw_generations.jsonl", fake, gen_cfg={"batch_size": 4}, teacher_meta={})
raw = {r["id"]: r for r in read_jsonl("outputs/generation/raw_generations.jsonl")}
pl = {p["id"]: p for p in plan}
recs = [validate_record(build_record(pl[i], raw[i])) for i in raw]
print(len(recs))
'''
    r = subprocess.run([sys.executable, "-I", "-c", code], cwd=tmp_path, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-3000:]
    assert r.stdout.strip().splitlines()[-1] == "6"
