import pandas as pd
import streamlit as st

from dashlib import data, ui

run = data.load_json("run_config.json")
cfg, params = run["config"], run["parameters"]
q, lora, t = cfg["quantization"], cfg["lora"], cfg["training"]
s, meta = data.load_json("training_summary.json"), data.load_json("run_metadata.json")

ui.page("Model & training")
st.markdown(f"**Base model:** {cfg['model']['name']}, trained on one {meta['nvidia_smi'].split(',')[0]} GPU in Google "
            "Colab. The original weights stay frozen in 4-bit form; only the LoRA adapter is trained.")

c = st.columns(5)
c[0].metric("Training examples", s["n_train"])
c[1].metric("Optimizer steps", s["global_step"])
c[2].metric("Training time", f"{s['train_metrics']['train_runtime'] / 60:.0f} min")
c[3].metric("Peak GPU memory", f"{s['max_memory_allocated_gb']:.2f} GB")
c[4].metric("Trainable parameters", f"{params['trainable_params'] / 1e6:.2f} M")

st.subheader("Loss")
train, val = ui.loss_points()
best = min(val, key=lambda p: p["loss"])
ui.show(ui.loss_figure(), "loss")
st.markdown(f"Validation loss fell from {val[0]['loss']:.3f} (step {val[0]['step']}) to **{best['loss']:.3f}** at step "
            f"{best['step']}, then stayed flat or rose slightly ({val[-1]['loss']:.3f} at step {val[-1]['step']}) while "
            "training loss kept falling. That is mild over-fitting, so the adapter from the best step was kept.")
with st.expander("Loss values as a table"):
    merged = pd.merge(pd.DataFrame(train), pd.DataFrame(val), on="step", how="outer", suffixes=("_train", "_val"))
    st.dataframe(merged.rename(columns={"step": "Step", "loss_train": "Training loss", "loss_val": "Validation loss"}),
                 hide_index=True)


def table(rows: dict) -> None:
    st.table(pd.DataFrame({"Setting": rows.keys(), "Value": [str(v) for v in rows.values()]}).set_index("Setting"))


left, right = st.columns(2)
with left:
    st.subheader("QLoRA settings")
    table({
        "Quantisation": f"{'4-bit' if q['load_in_4bit'] else 'none'} {q['quant_type'].upper()}",
        "Double quantisation": "yes" if q["double_quant"] else "no",
        "Compute type": f"{q['compute_dtype']} (fp16)",
        "LoRA rank (r)": lora["r"], "LoRA alpha": lora["alpha"], "LoRA dropout": lora["dropout"],
        "Target modules": f"{len(lora['target_modules'])}: {', '.join(lora['target_modules'])}",
        "Trainable parameters": f"{params['trainable_params']:,}",
    })
with right:
    st.subheader("Training settings")
    table({
        "Epochs": t["num_train_epochs"],
        "Learning rate": f"{t['learning_rate']} ({t['lr_scheduler_type']}, {t['warmup_ratio']:.0%} warm-up)",
        "Batch size": f"{t['per_device_train_batch_size']} × {t['gradient_accumulation_steps']} accumulation = "
                      f"{t['per_device_train_batch_size'] * t['gradient_accumulation_steps']}",
        "Maximum sequence length": f"{t['max_seq_length']:,} tokens (longest used: "
                                   f"{run['tokenisation_train']['max_len']:,})",
        "Optimizer": t["optim"], "Gradient clipping": t["max_grad_norm"], "Weight decay": t["weight_decay"],
        "Seed": t["seed"],
    })
st.caption("Software: Python " + meta["python"] + ", " + ", ".join(f"{k} {v}" for k, v in meta["packages"].items()))
