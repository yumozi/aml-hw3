"""Train a TinyTransformer for next-token prediction.

A single function `train_one_run(cfg)` does everything:
  - builds the model + optimizer + cosine-with-warmup LR schedule
  - runs `cfg.epochs` epochs of cross-entropy training
  - evaluates on the validation set after each epoch
  - tracks the best validation loss and saves that checkpoint
  - dumps per-epoch metrics to runs/<run_name>.json (so figures can be
    rebuilt later without re-training)

`run_all.py` calls this function once per (lr, model-size, ablation) config.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm

from utils import Config, set_seed, get_device, CHECKPOINT_DIR, RUNS_DIR
from data import build_dataloaders
from model import TinyTransformer


# ---------------------------------------------------------------------------
# LR schedule: linear warmup then cosine decay to 10% of peak
# ---------------------------------------------------------------------------
def safe_torch_save(obj: Any, path: Path, retries: int = 5, delay: float = 0.5) -> None:
    """torch.save with retry, working around OneDrive briefly locking files
    during sync. Writes to a .tmp file then atomically renames."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    last_err: Optional[Exception] = None
    for i in range(retries):
        try:
            torch.save(obj, tmp)
            os.replace(tmp, path)   # atomic on Windows + POSIX
            return
        except (OSError, RuntimeError) as e:
            last_err = e
            time.sleep(delay * (i + 1))   # back off a bit
    raise RuntimeError(f"torch.save failed after {retries} retries: {last_err}")


def cosine_warmup(step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.1) -> float:
    """Returns a multiplier in [min_ratio, 1.0]. step is 0-indexed."""
    if step < warmup_steps:
        return (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, progress)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------
def lm_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """logits: (B, T, V), targets: (B, T). Mean cross-entropy over all positions."""
    B, T, V = logits.shape
    return F.cross_entropy(logits.reshape(B * T, V), targets.reshape(B * T))


# ---------------------------------------------------------------------------
# Validation pass
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model: TinyTransformer, val_dl, device: torch.device) -> float:
    """Token-weighted mean cross-entropy across the validation set."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for x, y in val_dl:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits, _ = model(x)
        loss = lm_loss(logits, y)
        n = y.numel()
        total_loss += loss.item() * n
        total_tokens += n
    model.train()
    return total_loss / total_tokens


# ---------------------------------------------------------------------------
# Main training entry point
# ---------------------------------------------------------------------------
def train_one_run(cfg: Config, verbose: bool = True) -> Dict:
    """Train one model from scratch under the given Config. Returns the
    full metrics dict (and writes it to runs/<run_name>.json)."""
    set_seed(cfg.seed)
    device = get_device()

    train_dl, val_dl = build_dataloaders(cfg)
    model = TinyTransformer(cfg).to(device)

    optim = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        betas=cfg.betas,
        weight_decay=cfg.weight_decay,
    )

    total_steps = cfg.epochs * len(train_dl)
    warmup_steps = max(1, int(cfg.warmup_frac * total_steps))
    sched = LambdaLR(optim, lr_lambda=lambda s: cosine_warmup(s, total_steps, warmup_steps))

    metrics = {
        "config": cfg.to_dict(),
        "n_params": model.num_params(),
        "n_params_no_emb": model.num_params(exclude_embedding=True),
        "epochs": [],     # list of {epoch, train_loss, val_loss, val_ppl, lr, sec}
        "best_val_loss": float("inf"),
        "best_val_ppl": float("inf"),
        "best_epoch": -1,
    }

    ckpt_path = CHECKPOINT_DIR / f"{cfg.run_name}_best.pt"
    log_path = RUNS_DIR / f"{cfg.run_name}.json"

    if verbose:
        print(f"\n=== Run: {cfg.run_name} ===")
        print(f"  device={device}  params={metrics['n_params']:,}  "
              f"steps/epoch={len(train_dl)}  total_steps={total_steps}  "
              f"warmup={warmup_steps}")

    global_step = 0
    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        model.train()
        train_losses: List[float] = []

        bar = tqdm(train_dl, leave=False, disable=not verbose,
                   desc=f"epoch {epoch:02d}/{cfg.epochs}")
        for x, y in bar:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            logits, _ = model(x)
            loss = lm_loss(logits, y)

            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optim.step()
            sched.step()

            train_losses.append(loss.item())
            global_step += 1
            if verbose and global_step % cfg.log_every == 0:
                bar.set_postfix(loss=f"{loss.item():.4f}",
                                lr=f"{sched.get_last_lr()[0]:.2e}")

        val_loss = evaluate(model, val_dl, device)
        val_ppl = math.exp(val_loss)
        train_loss = sum(train_losses) / len(train_losses)
        sec = time.time() - t0

        metrics["epochs"].append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_ppl": val_ppl,
            "lr": sched.get_last_lr()[0],
            "sec": sec,
        })

        # Save best-val checkpoint
        if val_loss < metrics["best_val_loss"]:
            metrics["best_val_loss"] = val_loss
            metrics["best_val_ppl"] = val_ppl
            metrics["best_epoch"] = epoch
            safe_torch_save({"model": model.state_dict(), "config": cfg.to_dict()}, ckpt_path)

        # Optional per-epoch snapshots for attention-evolution studies
        if epoch in cfg.save_epochs:
            snap_path = CHECKPOINT_DIR / f"{cfg.run_name}_epoch{epoch:02d}.pt"
            safe_torch_save({"model": model.state_dict(), "config": cfg.to_dict()}, snap_path)

        if verbose:
            print(f"  epoch {epoch:02d} | train {train_loss:.4f} | "
                  f"val {val_loss:.4f} | ppl {val_ppl:7.2f} | "
                  f"lr {sched.get_last_lr()[0]:.2e} | {sec:.1f}s")

    # Persist metrics
    log_path.write_text(json.dumps(metrics, indent=2))
    if verbose:
        print(f"  best val loss: {metrics['best_val_loss']:.4f} "
              f"(ppl {metrics['best_val_ppl']:.2f}) at epoch {metrics['best_epoch']}")
        print(f"  -> {ckpt_path.name}, {log_path.name}")
    return metrics


# ---------------------------------------------------------------------------
# CLI: `python train.py` runs the headline config end-to-end.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    cfg = Config(run_name="headline")
    train_one_run(cfg)
