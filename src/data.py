"""Build training/validation tensors and DataLoaders for next-token prediction.

Pipeline:
    raw text  ->  BPE token IDs  ->  80/20 split on the *token stream*
                                ->  overlapping fixed-length windows
                                ->  (input, target) pairs where target is shifted by 1
                                ->  torch DataLoader

Splitting the token stream BEFORE windowing (not after) prevents leakage:
otherwise overlapping train and val windows would share most of their tokens,
and val PPL would look artificially good.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import torch
from torch.utils.data import Dataset, DataLoader

from utils import CORPUS_PATH, Config
from tokenizer import load_tokenizer, encode


# ---------------------------------------------------------------------------
# Token stream
# ---------------------------------------------------------------------------

def load_token_stream(corpus_path: Path = CORPUS_PATH) -> torch.Tensor:
    """Read the corpus and encode the entire thing into a flat tensor of IDs."""
    text = corpus_path.read_text(encoding="utf-8")
    tok = load_tokenizer()
    ids = encode(tok, text)
    return torch.tensor(ids, dtype=torch.long)


# ---------------------------------------------------------------------------
# Dataset of (input, target) windows
# ---------------------------------------------------------------------------

class NextTokenDataset(Dataset):
    """Slices a 1D token stream into overlapping windows.

    For each window of `seq_len + 1` consecutive tokens, we yield:
        input  = window[:seq_len]   (length seq_len)
        target = window[1:seq_len+1] (length seq_len, shifted right by 1)

    The model predicts target[i] from input[:i+1].
    """

    def __init__(self, tokens: torch.Tensor, seq_len: int, stride: int):
        assert tokens.dim() == 1
        assert stride > 0 and seq_len > 0
        self.tokens = tokens
        self.seq_len = seq_len
        self.stride = stride
        # Last valid window must end at index <= len(tokens) - 1, and a window
        # spans seq_len + 1 tokens (input plus the next-token target).
        self.n_windows = max(0, (len(tokens) - seq_len - 1) // stride + 1)

    def __len__(self) -> int:
        return self.n_windows

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.stride
        window = self.tokens[start : start + self.seq_len + 1]
        x = window[:-1]
        y = window[1:]
        return x, y


# ---------------------------------------------------------------------------
# Top-level helpers
# ---------------------------------------------------------------------------

def build_datasets(cfg: Config) -> Tuple[NextTokenDataset, NextTokenDataset]:
    """Return (train_ds, val_ds). Splits the token stream 80/20 BEFORE
    windowing so train and val never share tokens."""
    tokens = load_token_stream()
    n_train = int(len(tokens) * (1.0 - cfg.val_frac))
    train_tokens = tokens[:n_train]
    val_tokens = tokens[n_train:]

    train_ds = NextTokenDataset(train_tokens, cfg.seq_len, cfg.stride)
    val_ds = NextTokenDataset(val_tokens, cfg.seq_len, cfg.stride)
    return train_ds, val_ds


def build_dataloaders(cfg: Config) -> Tuple[DataLoader, DataLoader]:
    train_ds, val_ds = build_datasets(cfg)
    train_dl = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=0,  # Windows + small dataset: workers add overhead, no win
        pin_memory=True,
    )
    val_dl = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
        pin_memory=True,
    )
    return train_dl, val_dl


# ---------------------------------------------------------------------------
# CLI sanity check: `python data.py`
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from tokenizer import decode

    cfg = Config()
    tokens = load_token_stream()
    print(f"Corpus tokens: {len(tokens):,}")

    train_ds, val_ds = build_datasets(cfg)
    print(f"Train windows: {len(train_ds):,}  (seq_len={cfg.seq_len}, stride={cfg.stride})")
    print(f"Val   windows: {len(val_ds):,}")

    # Verify shift-by-one invariant on a few samples
    x0, y0 = train_ds[0]
    assert x0.shape == y0.shape == (cfg.seq_len,)
    assert torch.equal(x0[1:], y0[:-1]), "target must be input shifted by 1"
    print("\n[OK] shift-by-one invariant holds")

    # Quick eyeball: decoded input vs target
    tok = load_tokenizer()
    print("\nFirst train window (truncated to 80 chars):")
    print(f"  input  : {decode(tok, x0.tolist())[:80]!r}")
    print(f"  target : {decode(tok, y0.tolist())[:80]!r}")

    # DataLoader smoke test
    train_dl, val_dl = build_dataloaders(cfg)
    xb, yb = next(iter(train_dl))
    print(f"\nBatch shapes: x={tuple(xb.shape)}  y={tuple(yb.shape)}  dtype={xb.dtype}")
    print(f"Train batches/epoch: {len(train_dl)}")
    print(f"Val   batches/epoch: {len(val_dl)}")
