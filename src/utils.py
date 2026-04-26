"""Shared utilities: reproducibility, device selection, and Config dataclass.

Every other module imports from here so that there is exactly one place to
change a hyperparameter or a seed.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Project paths (resolve relative to the repo root, not the cwd)
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
CORPUS_PATH = ROOT / "corpus.txt"
TOKENIZER_PATH = ROOT / "checkpoints" / "bpe_tokenizer.json"
CHECKPOINT_DIR = ROOT / "checkpoints"
RUNS_DIR = ROOT / "runs"
FIGURES_DIR = ROOT / "figures"

for _d in (CHECKPOINT_DIR, RUNS_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int = 42) -> None:
    """Set every RNG we touch. Deterministic cuDNN is left off because it
    massively slows training and we don't need bit-exactness — same seed +
    same hardware gives reproducible-enough numbers for this assignment."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class Config:
    """All hyperparameters for one training run. A single dataclass keeps
    every run self-describing and trivially serializable to JSON."""

    # identity
    run_name: str = "headline"
    seed: int = 42

    # data
    vocab_size: int = 500
    seq_len: int = 128
    stride: int = 64
    val_frac: float = 0.20

    # model
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 512
    dropout: float = 0.1
    use_rope: bool = True  # set False for the no-PE ablation

    # optimization
    batch_size: int = 64
    epochs: int = 30
    lr: float = 3e-4
    weight_decay: float = 0.01
    betas: tuple = (0.9, 0.95)
    warmup_frac: float = 0.05  # fraction of total steps used for linear warmup
    grad_clip: float = 1.0

    # logging
    log_every: int = 50  # steps
    # Epochs at which to also dump a checkpoint (used by the headline run to
    # study how attention evolves during training). Empty by default.
    save_epochs: tuple = ()

    def to_dict(self) -> dict:
        return asdict(self)
