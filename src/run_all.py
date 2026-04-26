"""End-to-end driver: trains every model and produces every figure.

Runs (10 total):
  1) headline                 d_model=128, n_heads=4, lr=3e-4   (with snapshots)
  2-9) 3x3 sweep              {small, medium, large} x {1e-4, 3e-4, 1e-3}
       (the medium/3e-4 cell IS the headline run, so it's not retrained)
 10) no_pe ablation           medium model, lr=3e-4, RoPE disabled

Then renders:
  figures/loss_headline.png
  figures/sweep_loss_grid.png, figures/sweep_ppl_heatmap.png
  figures/ablation_no_pe.png
  figures/attn_headline_best.png
  figures/attn_evolution.png
  figures/samples_headline_best.txt

Total wall-clock on a 4090: a few minutes (~10-30s per run).
"""

from __future__ import annotations

import argparse
import time

from utils import Config
from train import train_one_run
from visualize import (
    plot_loss_curves,
    plot_sweep_grid,
    plot_sweep_ppl_heatmap,
    plot_no_pe_comparison,
    plot_attention_heatmaps,
    plot_attention_evolution,
    sample_generations,
)


# ---------------------------------------------------------------------------
# Sweep specification
# ---------------------------------------------------------------------------
SIZES = {
    "small":  dict(d_model=64,  n_heads=4, d_ff=256),
    "medium": dict(d_model=128, n_heads=4, d_ff=512),
    "large":  dict(d_model=192, n_heads=6, d_ff=768),
}
LRS = ["1e-4", "3e-4", "1e-3"]
LR_VALUES = {"1e-4": 1e-4, "3e-4": 3e-4, "1e-3": 1e-3}

HEADLINE_NAME = "headline"          # also fills the medium/3e-4 sweep cell
SNAP_EPOCHS = (1, 3, 10, 30)         # for attention-evolution figure


def run_name(size: str, lr: str) -> str:
    """Map (size, lr) -> the run_name used on disk. The medium/3e-4 cell
    is the headline run so we don't duplicate that 30-epoch run."""
    if size == "medium" and lr == "3e-4":
        return HEADLINE_NAME
    return f"{size}_lr{lr}"


# ---------------------------------------------------------------------------
# Build configs
# ---------------------------------------------------------------------------
def make_headline_cfg() -> Config:
    return Config(
        run_name=HEADLINE_NAME,
        save_epochs=SNAP_EPOCHS,    # snapshots for attention evolution
        # everything else uses defaults (medium model, lr=3e-4)
    )


def make_sweep_cfg(size: str, lr: str) -> Config:
    sd = SIZES[size]
    return Config(
        run_name=run_name(size, lr),
        d_model=sd["d_model"],
        n_heads=sd["n_heads"],
        d_ff=sd["d_ff"],
        lr=LR_VALUES[lr],
    )


def make_no_pe_cfg() -> Config:
    return Config(
        run_name="no_pe",
        use_rope=False,
        # medium model, headline LR, otherwise default
    )


# ---------------------------------------------------------------------------
# Training driver
# ---------------------------------------------------------------------------
def run_all_training(skip_existing: bool = False):
    from utils import RUNS_DIR

    runs_to_do = []

    # 1) headline (also covers the medium/3e-4 sweep cell)
    runs_to_do.append(make_headline_cfg())

    # 2..9) the 8 remaining sweep cells
    for size in SIZES:
        for lr in LRS:
            if size == "medium" and lr == "3e-4":
                continue  # already covered by the headline
            runs_to_do.append(make_sweep_cfg(size, lr))

    # 10) no-PE ablation
    runs_to_do.append(make_no_pe_cfg())

    print(f"Will train {len(runs_to_do)} runs:")
    for c in runs_to_do:
        print(f"  - {c.run_name}  (d_model={c.d_model}, n_heads={c.n_heads}, "
              f"d_ff={c.d_ff}, lr={c.lr}, use_rope={c.use_rope})")

    t_start = time.time()
    for c in runs_to_do:
        log_exists = (RUNS_DIR / f"{c.run_name}.json").exists()
        if skip_existing and log_exists:
            print(f"\n[skip] {c.run_name} (log exists)")
            continue
        train_one_run(c)
    print(f"\nAll training done in {time.time() - t_start:.1f}s")


# ---------------------------------------------------------------------------
# Figure driver
# ---------------------------------------------------------------------------
def render_all_figures():
    from utils import RUNS_DIR, CHECKPOINT_DIR

    sweep_names = [[run_name(s, lr) for lr in LRS] for s in SIZES]
    size_labels = ["small (d=64)", "medium (d=128)", "large (d=192)"]
    lr_labels   = [f"lr={lr}" for lr in LRS]

    print("\n--- Rendering figures ---")
    out = []

    out.append(plot_loss_curves(HEADLINE_NAME, save_name="loss_headline.png"))
    out.append(plot_sweep_grid(sweep_names, size_labels, lr_labels))
    out.append(plot_sweep_ppl_heatmap(sweep_names, size_labels, lr_labels))
    out.append(plot_no_pe_comparison(HEADLINE_NAME, "no_pe"))
    out.append(plot_attention_heatmaps(f"{HEADLINE_NAME}_best", n_tokens=24,
                                       save_name="attn_headline_best.png"))

    # attention evolution: only include epochs whose snapshots exist
    snap_eps = [ep for ep in SNAP_EPOCHS
                if (CHECKPOINT_DIR / f"{HEADLINE_NAME}_epoch{ep:02d}.pt").exists()]
    if len(snap_eps) >= 2:
        out.append(plot_attention_evolution(HEADLINE_NAME, snap_eps,
                                            n_tokens=24, layer=1, head=0))

    prompts = [
        "First Citizen:\nBefore we proceed",
        "ROMEO:\nBut soft, what light",
        "To be, or not to be",
    ]
    out.append(sample_generations(f"{HEADLINE_NAME}_best", prompts,
                                  max_new_tokens=160))

    print("\nWrote:")
    for p in out:
        print(f"  {p}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train every run + render every figure.")
    ap.add_argument("--skip-existing", action="store_true",
                    help="Skip runs whose runs/<name>.json already exists.")
    ap.add_argument("--figures-only", action="store_true",
                    help="Skip training; just rebuild figures from existing logs.")
    args = ap.parse_args()

    if not args.figures_only:
        run_all_training(skip_existing=args.skip_existing)
    render_all_figures()
