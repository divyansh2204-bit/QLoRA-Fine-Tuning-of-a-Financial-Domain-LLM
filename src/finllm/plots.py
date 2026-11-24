"""Loss curves and comparison charts (matplotlib, headless)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def split_log_history(history: list[dict[str, Any]]) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
    """(train [(step, loss)], eval [(step, eval_loss)]) from Trainer.state.log_history / train_log.jsonl rows."""
    train, ev = {}, {}
    for h in history:
        if "loss" in h and "step" in h:
            train[int(h["step"])] = float(h["loss"])
        if "eval_loss" in h and "step" in h:
            ev[int(h["step"])] = float(h["eval_loss"])
    return sorted(train.items()), sorted(ev.items())


def plot_loss(history: list[dict[str, Any]], out_path: str | Path, title: str = "QLoRA training") -> Path:
    train, ev = split_log_history(history)
    if not train:
        raise ValueError("no training-loss entries in the log history")
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    ax.plot([s for s, _ in train], [l for _, l in train], color="#2a6fdb", lw=1.6, label="training loss")
    if ev:
        ax.plot([s for s, _ in ev], [l for _, l in ev], color="#d9480f", lw=1.6, marker="o", ms=3,
                label="validation loss")
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("cross-entropy (answer tokens only)")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
