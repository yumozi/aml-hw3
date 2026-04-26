"""All figures for the report.

Every function takes the run logs / checkpoints we already produced and
writes a PNG into `figures/`. Nothing here re-trains anything — figures
are reproducible from `runs/*.json` and `checkpoints/*.pt` alone.

Public entry points:
    plot_loss_curves(run_name)                    -- single run train/val loss
    plot_sweep_grid(run_names_3x3)                -- 3x3 LR x size loss panels
    plot_sweep_ppl_bar(run_names_3x3)             -- 3x3 best-val PPL heatmap/bars
    plot_no_pe_comparison(headline, no_pe)        -- ablation: with vs without RoPE
    plot_attention_heatmaps(run_name, n_tokens)   -- per-layer per-head heatmaps
    plot_attention_evolution(headline, n_tokens)  -- same input across epochs
    sample_generations(run_name, prompts)         -- qualitative text samples
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch

from utils import Config, FIGURES_DIR, RUNS_DIR, CHECKPOINT_DIR, get_device
from tokenizer import load_tokenizer, encode, decode
from data import load_token_stream
from model import TinyTransformer


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _load_metrics(run_name: str) -> dict:
    return json.loads((RUNS_DIR / f"{run_name}.json").read_text())


def _load_model(ckpt_name: str) -> TinyTransformer:
    """ckpt_name without .pt extension."""
    path = CHECKPOINT_DIR / f"{ckpt_name}.pt"
    blob = torch.load(path, map_location="cpu", weights_only=False)
    cfg = Config(**blob["config"])
    model = TinyTransformer(cfg)
    model.load_state_dict(blob["model"])
    return model.to(get_device()).eval()


def _val_token_ids(start: int = 0, n: int = 32) -> List[int]:
    """Pull a contiguous slice of validation tokens (last 20% of the corpus)."""
    tokens = load_token_stream()
    n_train = int(len(tokens) * 0.80)
    val = tokens[n_train:]
    return val[start : start + n].tolist()


def _short_labels_for(ids: Sequence[int], max_len: int = 8) -> List[str]:
    """Pretty short labels for axis ticks: one BPE piece per token, truncated."""
    tok = load_tokenizer()
    # Decode each token individually to get its surface form
    labels = []
    for i in ids:
        s = tok.decode([i])
        s = s.replace("\n", "\\n").replace("\r", "")
        if len(s) == 0:
            s = repr(tok.id_to_token(i))
        labels.append(s[:max_len])
    return labels


# ---------------------------------------------------------------------------
# 1. Loss curves (single run)
# ---------------------------------------------------------------------------
def plot_loss_curves(run_name: str, save_name: Optional[str] = None) -> Path:
    m = _load_metrics(run_name)
    epochs = [e["epoch"] for e in m["epochs"]]
    train = [e["train_loss"] for e in m["epochs"]]
    val   = [e["val_loss"] for e in m["epochs"]]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(epochs, train, label="train", lw=2)
    ax.plot(epochs, val,   label="val",   lw=2)
    ax.axvline(m["best_epoch"], color="grey", ls="--", lw=1,
               label=f"best (ep {m['best_epoch']}, ppl {m['best_val_ppl']:.1f})")
    ax.set_xlabel("epoch"); ax.set_ylabel("cross-entropy loss")
    ax.set_title(f"Loss curves — {run_name}")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    out = FIGURES_DIR / (save_name or f"loss_{run_name}.png")
    fig.savefig(out, dpi=160); plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# 2. 3x3 sweep panels
# ---------------------------------------------------------------------------
def plot_sweep_grid(
    run_names: List[List[str]],     # rows = sizes, cols = LRs
    row_labels: List[str],
    col_labels: List[str],
    save_name: str = "sweep_loss_grid.png",
) -> Path:
    """Each cell: train+val loss curves for one (size, lr) config."""
    nrows = len(run_names); ncols = len(run_names[0])
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 2.6 * nrows),
                             sharex=True, sharey=True)
    # Determine a global y-range so cells are visually comparable
    all_vals = []
    for row in run_names:
        for rn in row:
            m = _load_metrics(rn)
            all_vals += [e["train_loss"] for e in m["epochs"]]
            all_vals += [e["val_loss"]   for e in m["epochs"]]
    ymin, ymax = min(all_vals) * 0.95, max(all_vals) * 1.05

    for i, row in enumerate(run_names):
        for j, rn in enumerate(row):
            ax = axes[i, j] if nrows > 1 else axes[j]
            m = _load_metrics(rn)
            epochs = [e["epoch"] for e in m["epochs"]]
            ax.plot(epochs, [e["train_loss"] for e in m["epochs"]], lw=1.5, label="train")
            ax.plot(epochs, [e["val_loss"]   for e in m["epochs"]], lw=1.5, label="val")
            ax.set_ylim(ymin, ymax)
            ax.grid(alpha=0.3)
            ax.set_title(f"ppl={m['best_val_ppl']:.1f}", fontsize=9)
            if i == 0:
                ax.set_title(f"{col_labels[j]}\nppl={m['best_val_ppl']:.1f}", fontsize=9)
            if j == 0:
                ax.set_ylabel(f"{row_labels[i]}\nloss", fontsize=9)
            if i == nrows - 1:
                ax.set_xlabel("epoch")
    axes[0, 0].legend(fontsize=8, loc="upper right")
    fig.suptitle("Hyperparameter sweep: train/val loss per (model size × LR)", y=1.00)
    fig.tight_layout()
    out = FIGURES_DIR / save_name
    fig.savefig(out, dpi=160, bbox_inches="tight"); plt.close(fig)
    return out


def plot_sweep_ppl_heatmap(
    run_names: List[List[str]],
    row_labels: List[str],
    col_labels: List[str],
    save_name: str = "sweep_ppl_heatmap.png",
) -> Path:
    """Best-val PPL as a heatmap over (model size × LR)."""
    ppl = np.array([[_load_metrics(rn)["best_val_ppl"] for rn in row] for row in run_names])
    fig, ax = plt.subplots(figsize=(5.0, 4.0))
    im = ax.imshow(ppl, cmap="viridis_r", aspect="auto")
    for i in range(ppl.shape[0]):
        for j in range(ppl.shape[1]):
            ax.text(j, i, f"{ppl[i, j]:.1f}", ha="center", va="center",
                    color="white", fontsize=11, fontweight="bold")
    ax.set_xticks(range(len(col_labels))); ax.set_xticklabels(col_labels)
    ax.set_yticks(range(len(row_labels))); ax.set_yticklabels(row_labels)
    ax.set_xlabel("learning rate"); ax.set_ylabel("model size")
    ax.set_title("Best validation perplexity (lower is better)")
    fig.colorbar(im, ax=ax, label="val PPL")
    fig.tight_layout()
    out = FIGURES_DIR / save_name
    fig.savefig(out, dpi=160); plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# 3. RoPE vs no-PE ablation
# ---------------------------------------------------------------------------
def plot_no_pe_comparison(headline: str, no_pe: str,
                          save_name: str = "ablation_no_pe.png") -> Path:
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for name, label, color in [(headline, "with RoPE", "tab:blue"),
                                (no_pe,    "no positional encoding", "tab:red")]:
        m = _load_metrics(name)
        ep = [e["epoch"] for e in m["epochs"]]
        ax.plot(ep, [e["val_loss"] for e in m["epochs"]],
                lw=2, color=color, label=f"{label} (val, best ppl {m['best_val_ppl']:.1f})")
        ax.plot(ep, [e["train_loss"] for e in m["epochs"]],
                lw=1, color=color, ls=":", alpha=0.7)
    ax.set_xlabel("epoch"); ax.set_ylabel("cross-entropy loss")
    ax.set_title("Ablation: positional encoding on vs off")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    out = FIGURES_DIR / save_name
    fig.savefig(out, dpi=160); plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# 4. Attention heatmaps
# ---------------------------------------------------------------------------
@torch.no_grad()
def _attn_for(model: TinyTransformer, ids: List[int]) -> List[torch.Tensor]:
    device = next(model.parameters()).device
    x = torch.tensor([ids], dtype=torch.long, device=device)
    _, attn = model(x, return_attn=True)
    # Each entry: (1, H, T, T) -> (H, T, T) on CPU
    return [a[0].cpu() for a in attn]


def plot_attention_heatmaps(
    ckpt_name: str,
    n_tokens: int = 24,
    val_offset: int = 0,
    save_name: Optional[str] = None,
) -> Path:
    """Per-layer × per-head attention heatmaps for one validation slice."""
    model = _load_model(ckpt_name)
    ids = _val_token_ids(start=val_offset, n=n_tokens)
    labels = _short_labels_for(ids)
    attn = _attn_for(model, ids)         # list of (H, T, T)

    n_layers = len(attn)
    n_heads = attn[0].shape[0]
    fig, axes = plt.subplots(n_layers, n_heads,
                             figsize=(2.2 * n_heads, 2.2 * n_layers),
                             squeeze=False)
    for li in range(n_layers):
        for hi in range(n_heads):
            ax = axes[li, hi]
            im = ax.imshow(attn[li][hi].numpy(), cmap="viridis", vmin=0, vmax=1, aspect="auto")
            ax.set_title(f"L{li+1} H{hi+1}", fontsize=9)
            ax.set_xticks(range(len(labels)));  ax.set_yticks(range(len(labels)))
            if li == n_layers - 1:
                ax.set_xticklabels(labels, rotation=90, fontsize=6)
            else:
                ax.set_xticklabels([])
            if hi == 0:
                ax.set_yticklabels(labels, fontsize=6)
            else:
                ax.set_yticklabels([])
    fig.suptitle(f"Attention heatmaps — {ckpt_name}  ({n_tokens} val tokens)", y=1.00)
    fig.tight_layout()
    out = FIGURES_DIR / (save_name or f"attn_{ckpt_name}.png")
    fig.savefig(out, dpi=160, bbox_inches="tight"); plt.close(fig)
    return out


def plot_attention_evolution(
    headline_ckpt_prefix: str,
    epochs_to_show: Sequence[int],
    n_tokens: int = 24,
    val_offset: int = 0,
    head: int = 0,
    layer: int = 0,
    save_name: str = "attn_evolution.png",
) -> Path:
    """One head's attention map across multiple training epochs.
    Requires snapshots saved as `<prefix>_epoch{NN}.pt`."""
    ids = _val_token_ids(start=val_offset, n=n_tokens)
    labels = _short_labels_for(ids)

    fig, axes = plt.subplots(1, len(epochs_to_show),
                             figsize=(2.6 * len(epochs_to_show), 2.8),
                             squeeze=False)
    for j, ep in enumerate(epochs_to_show):
        ckpt = f"{headline_ckpt_prefix}_epoch{ep:02d}"
        model = _load_model(ckpt)
        attn = _attn_for(model, ids)
        a = attn[layer][head].numpy()
        ax = axes[0, j]
        im = ax.imshow(a, cmap="viridis", vmin=0, vmax=1, aspect="auto")
        ax.set_title(f"epoch {ep}", fontsize=10)
        ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=90, fontsize=6)
        if j == 0:
            ax.set_yticklabels(labels, fontsize=6)
        else:
            ax.set_yticklabels([])
    fig.suptitle(f"Attention evolution (layer {layer+1}, head {head+1})", y=1.02)
    fig.tight_layout()
    out = FIGURES_DIR / save_name
    fig.savefig(out, dpi=160, bbox_inches="tight"); plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# 5. Sample generations
# ---------------------------------------------------------------------------
@torch.no_grad()
def sample_generations(
    ckpt_name: str,
    prompts: Iterable[str],
    max_new_tokens: int = 120,
    temperature: float = 0.9,
    top_k: int = 40,
    save_name: Optional[str] = None,
) -> Path:
    """Generate text samples and save them as a plain text file (good for
    embedding in the report as a verbatim block)."""
    model = _load_model(ckpt_name)
    tok = load_tokenizer()
    device = next(model.parameters()).device

    out_lines: List[str] = []
    for p in prompts:
        ids = encode(tok, p)
        idx = torch.tensor([ids], dtype=torch.long, device=device)
        gen = model.generate(idx, max_new_tokens=max_new_tokens,
                             temperature=temperature, top_k=top_k)[0].tolist()
        text = decode(tok, gen)
        out_lines.append("=" * 72)
        out_lines.append(f"PROMPT: {p!r}")
        out_lines.append(f"(temp={temperature}, top_k={top_k})")
        out_lines.append("-" * 72)
        out_lines.append(text)
        out_lines.append("")
    out = FIGURES_DIR / (save_name or f"samples_{ckpt_name}.txt")
    out.write_text("\n".join(out_lines), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# CLI: regenerate every figure from existing logs (cheap, no training).
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # This block is meant to be run AFTER run_all.py finishes. It assumes the
    # standard run names produced there. If a run is missing it just skips it.
    import sys

    HEADLINE = "headline_best"
    SIZES = ["small", "medium", "large"]
    LRS = ["1e-4", "3e-4", "1e-3"]
    sweep_names = [[f"sweep_{s}_lr{lr}" for lr in LRS] for s in SIZES]
    size_labels = ["small (d=64)", "medium (d=128)", "large (d=192)"]
    lr_labels = [f"lr={lr}" for lr in LRS]

    made = []

    # 1. headline loss curves
    try: made.append(plot_loss_curves("headline"))
    except FileNotFoundError as e: print(f"skip loss_headline: {e}")

    # 2. sweep figures
    if all((RUNS_DIR / f"{n}.json").exists() for row in sweep_names for n in row):
        made.append(plot_sweep_grid(sweep_names, size_labels, lr_labels))
        made.append(plot_sweep_ppl_heatmap(sweep_names, size_labels, lr_labels))

    # 3. ablation
    if (RUNS_DIR / "no_pe.json").exists():
        made.append(plot_no_pe_comparison("headline", "no_pe"))

    # 4. attention heatmaps for headline
    if (CHECKPOINT_DIR / "headline_best.pt").exists():
        made.append(plot_attention_heatmaps("headline_best", n_tokens=24))

    # 5. attention evolution (only if snapshots exist)
    snap_eps = [ep for ep in (1, 3, 10, 30) if (CHECKPOINT_DIR / f"headline_epoch{ep:02d}.pt").exists()]
    if len(snap_eps) >= 2:
        made.append(plot_attention_evolution("headline", snap_eps, n_tokens=24, layer=0, head=0))

    # 6. sample generations
    if (CHECKPOINT_DIR / "headline_best.pt").exists():
        prompts = [
            "First Citizen:\nBefore we proceed",
            "ROMEO:\nBut soft, what light",
            "To be, or not to be",
        ]
        made.append(sample_generations("headline_best", prompts))

    print("Wrote:")
    for p in made:
        print(f"  {p}")
