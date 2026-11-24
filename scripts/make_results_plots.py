#!/usr/bin/env python
"""PHASE D: result charts from the measured Colab run + the saved RAG outputs.

    .venv/bin/python scripts/make_results_plots.py --run results/colab/training/unpacked --scores results/evaluation

Writes results/plots/{loss_curve,benchmark_comparison,internal_test}.png. Colours follow the system, never its rank:
base = blue, fine-tuned = orange, RAG (qwen2.5:7b) = aqua (first three slots of the dataviz reference palette).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e0"
COL = {"base": "#2a78d6", "finetuned": "#eb6834", "rag": "#1baf7a"}
plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                     "savefig.facecolor": SURFACE})


def _clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def loss_plot(run: Path, out: Path) -> None:
    hist = json.loads((run / "training/log_history.json").read_text())
    summ = json.loads((run / "training/training_summary.json").read_text())
    tr = sorted({h["step"]: h["loss"] for h in hist if "loss" in h}.items())
    first: dict[int, float] = {}
    for h in hist:                 # keep the FIRST eval per step: the final extra eval at step 72 is the reloaded best
        if "eval_loss" in h:       # checkpoint (step 30), not the model at step 72
            first.setdefault(h["step"], h["eval_loss"])
    ev = sorted(first.items())
    best_step = int(summ["best_checkpoint"].rsplit("-", 1)[1])
    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=160)
    ax.plot([s for s, _ in tr], [l for _, l in tr], color=COL["base"], lw=2, label="training loss (every 2 steps)")
    ax.plot([s for s, _ in ev], [l for _, l in ev], color=COL["finetuned"], lw=2, marker="o", ms=5,
            markeredgecolor=SURFACE, markeredgewidth=1.5, label="validation loss (2 held-out reports)")
    bl = dict(ev)[best_step]
    ax.annotate(f"best checkpoint: step {best_step}, val {bl:.3f}\n(kept as the adapter)", xy=(best_step, bl),
                xytext=(best_step + 6, bl + 0.22), color=INK2, fontsize=8.5,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    for e in (24, 48):
        ax.axvline(e, color=GRID, lw=1, zorder=0)
        ax.text(e + 0.6, 0.015, f"epoch {e // 24 + 1} →", color=INK2, fontsize=8)
    ax.set_xlabel("optimizer step (effective batch 16)")
    ax.set_ylabel("cross-entropy on answer tokens")
    ax.set_title("QLoRA fine-tuning of Qwen2.5-1.5B-Instruct (Colab T4, 72 steps, 23 min)", loc="left", fontsize=10.5)
    ax.set_ylim(0, 0.75)
    _clean(ax)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "loss_curve.png")
    plt.close(fig)


SYSTEMS = [  # (label, system prefix, mode, colour key)
    ("Base 1.5B · closed-book", "base", "closed_book", "base"),
    ("Fine-tuned 1.5B · closed-book", "finetuned", "closed_book", "finetuned"),
    ("Base 1.5B · RAG's sources", "base", "rag_context", "base"),
    ("Fine-tuned 1.5B · RAG's sources", "finetuned", "rag_context", "finetuned"),
    ("RAG · qwen2.5:7b · own retrieval", "rag", "rag_own_retrieval", "rag"),
]


def benchmark_plot(scores: Path, out: Path) -> None:
    df = pd.read_csv(scores / "benchmark_scores.csv")
    df["sys"] = df["system"].str.split(":").str[0].replace({"rag_qwen2.5-7b": "rag"})
    metrics = [("Factually correct", "factual_correct", True, 17, "higher is better"),
               ("Correct abstention on unanswerable", "correct_abstention", False, 3, "higher is better"),
               ("Answers with unsupported numbers", "unsupported", None, 20, "lower is better"),
               ("Abstained on answerable", "over_abstention", True, 17, "lower is better")]
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.9), dpi=160, sharey=True)
    for ax, (title, col, ans, den, note) in zip(axes, metrics):
        vals = []
        for label, s, m, ck in SYSTEMS:
            g = df[(df.sys == s) & (df["mode"] == m)]
            if col == "unsupported":
                v = int((g["n_unsupported_numbers"] > 0).sum())
            else:
                g = g[g.answerable == ans]
                v = int(g[col].fillna(False).astype(bool).sum())
            vals.append((label, v, ck))
        y = list(range(len(vals)))[::-1]
        ax.barh(y, [v for _, v, _ in vals], color=[COL[c] for *_, c in vals], height=0.62, edgecolor=SURFACE, lw=2)
        for yi, (_, v, _) in zip(y, vals):
            ax.text(v + den * 0.02, yi, f"{v}/{den}", va="center", fontsize=8.5, color=INK)
        ax.set_xlim(0, den * 1.22)
        ax.set_title(f"{title}\n({note})", loc="left", fontsize=9.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_yticks(list(range(len(SYSTEMS)))[::-1], [s[0] for s in SYSTEMS])
    fig.suptitle("20-question benchmark (17 answerable + 3 unanswerable; gold answers NEEDS HUMAN VERIFICATION). "
                 "RAG uses a 7B model vs the 1.5B student: model size is a confounder.", x=0.01, ha="left",
                 fontsize=9.5, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out / "benchmark_comparison.png")
    plt.close(fig)


def internal_plot(scores: Path, out: Path) -> None:
    s = json.loads((scores / "summary.json").read_text())["internal_test"]
    keys = [("rouge_l_f1", "ROUGE-L F1 vs\nteacher reference"), ("ref_number_recall", "reference numbers\nreproduced"),
            ("numbers_grounded", "all numbers in\nexcerpt (value+unit)"), ("source_line_ok", "exact canonical\n'Source:' line"),
            ("abstention_ok", "abstains exactly\nwhen it should")]
    b = s["base:Qwen2.5-1.5B-Instruct"]["all"]
    f = s["finetuned:Qwen2.5-1.5B-Instruct"]["all"]
    fig, ax = plt.subplots(figsize=(8.2, 3.8), dpi=160)
    x = range(len(keys))
    w = 0.36
    ax.bar([i - w / 2 - 0.01 for i in x], [b[k] for k, _ in keys], w, color=COL["base"], label="base 1.5B")
    ax.bar([i + w / 2 + 0.01 for i in x], [f[k] for k, _ in keys], w, color=COL["finetuned"], label="fine-tuned 1.5B")
    for i, (k, _) in enumerate(keys):
        ax.text(i - w / 2 - 0.01, b[k] + 0.02, f"{b[k]:.2f}", ha="center", fontsize=8)
        ax.text(i + w / 2 + 0.01, f[k] + 0.02, f"{f[k]:.2f}", ha="center", fontsize=8)
    ax.set_xticks(list(x), [l for _, l in keys])
    ax.set_ylim(0, 1.12)
    ax.set_title("Internal test: 46 generated items from 2 unseen reports, answered with their excerpt",
                 loc="left", fontsize=10)
    _clean(ax)
    ax.legend(frameon=False, loc="upper left", ncols=2)
    fig.tight_layout()
    fig.savefig(out / "internal_test.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/colab/training/unpacked")
    ap.add_argument("--scores", default="results/evaluation")
    ap.add_argument("--out", default="results/plots")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    loss_plot(Path(a.run), out)
    benchmark_plot(Path(a.scores), out)
    internal_plot(Path(a.scores), out)
    print("wrote", sorted(p.name for p in out.glob("*.png")))


if __name__ == "__main__":
    main()
