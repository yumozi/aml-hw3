"""Tiny Transformer language model — implemented from scratch.

Components (in the order they appear below):
  - RMSNorm                : root-mean-square normalization (LLaMA-style)
  - precompute_rope        : precompute cos/sin tables for RoPE
  - apply_rope             : rotate the (Q, K) pair embeddings in-place
  - MultiHeadSelfAttention : Q/K/V projections, RoPE on Q/K, causal mask, attention
  - FeedForward            : 2-layer MLP with GELU
  - TransformerBlock       : pre-norm + attention + residual; pre-norm + FFN + residual
  - TinyTransformer        : embedding -> N blocks -> final RMSNorm -> output head

Design notes:
  * Pre-norm (RMSNorm BEFORE the sublayer, residual AFTER) — much more stable
    than post-norm at depth 2 without warmup tricks.
  * No biases anywhere — modern practice (LLaMA), fewer params, no quality loss.
  * Output projection weights are TIED to the input embedding (saves params
    and mildly regularizes).
  * `forward(..., return_attn=True)` returns per-layer attention weights for
    visualization.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import Config


# ===========================================================================
# RMSNorm
# ===========================================================================
class RMSNorm(nn.Module):
    """y = x / sqrt(mean(x^2) + eps) * gain

    Cheaper than LayerNorm (no mean subtraction, no bias). Standard in LLaMA,
    Qwen, Mistral. Acts on the last dimension.
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.gain = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # rms over the last dim, keepdim so it broadcasts
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * rms * self.gain


# ===========================================================================
# Rotary Position Embedding (RoPE)
# ===========================================================================
def precompute_rope(head_dim: int, max_seq_len: int, base: float = 10000.0,
                    device=None, dtype=torch.float32) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (cos, sin) of shape (max_seq_len, head_dim/2).

    For each even-indexed pair (2i, 2i+1) of the head dimension we rotate
    by angle (position * inv_freq[i]).
    """
    assert head_dim % 2 == 0, "RoPE needs an even head_dim"
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=dtype) / head_dim))
    positions = torch.arange(max_seq_len, device=device, dtype=dtype)
    freqs = torch.outer(positions, inv_freq)            # (T, head_dim/2)
    return freqs.cos(), freqs.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply RoPE rotation to x.

    x:   (B, H, T, head_dim)
    cos: (T, head_dim/2)
    sin: (T, head_dim/2)

    For each pair (x[..., 2i], x[..., 2i+1]) we apply the 2D rotation by
    angle theta_{t,i}. The result keeps the same shape as x but injects
    relative-position information into the dot product Q.K^T.
    """
    # Split the head dim into even and odd channels
    x_even = x[..., 0::2]   # (B, H, T, head_dim/2)
    x_odd  = x[..., 1::2]
    # Broadcast cos/sin to (1, 1, T, head_dim/2)
    cos_b = cos.unsqueeze(0).unsqueeze(0)
    sin_b = sin.unsqueeze(0).unsqueeze(0)
    # 2D rotation:  (x_even', x_odd') = (x_even*cos - x_odd*sin,
    #                                    x_even*sin + x_odd*cos)
    out_even = x_even * cos_b - x_odd * sin_b
    out_odd  = x_even * sin_b + x_odd * cos_b
    # Interleave back: out[..., 0::2] = out_even, out[..., 1::2] = out_odd
    out = torch.empty_like(x)
    out[..., 0::2] = out_even
    out[..., 1::2] = out_odd
    return out


# ===========================================================================
# Multi-head self-attention with causal mask
# ===========================================================================
class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float, use_rope: bool):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_rope = use_rope
        self.scale = 1.0 / math.sqrt(self.head_dim)

        # Fused QKV projection: cheaper than three separate Linears
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: Optional[torch.Tensor] = None,
        sin: Optional[torch.Tensor] = None,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T, C = x.shape
        H, D = self.n_heads, self.head_dim

        # Project once, then split into Q, K, V
        qkv = self.qkv(x)                          # (B, T, 3C)
        q, k, v = qkv.chunk(3, dim=-1)             # each (B, T, C)
        # Reshape to (B, H, T, D) so that we can compute per-head attention
        q = q.view(B, T, H, D).transpose(1, 2)
        k = k.view(B, T, H, D).transpose(1, 2)
        v = v.view(B, T, H, D).transpose(1, 2)

        if self.use_rope:
            assert cos is not None and sin is not None
            # cos/sin only need the first T positions
            q = apply_rope(q, cos[:T], sin[:T])
            k = apply_rope(k, cos[:T], sin[:T])

        # Scaled dot-product attention with causal mask
        # scores: (B, H, T, T)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        # Causal mask: position i must not attend to positions j > i
        causal = torch.ones(T, T, device=x.device, dtype=torch.bool).triu(diagonal=1)
        scores = scores.masked_fill(causal, float("-inf"))
        attn = F.softmax(scores, dim=-1)            # (B, H, T, T)
        attn_out_weights = attn if return_attn else None
        attn = self.attn_dropout(attn)

        # Weighted sum of values
        y = torch.matmul(attn, v)                   # (B, H, T, D)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.out(y))
        return y, attn_out_weights


# ===========================================================================
# Position-wise feed-forward network
# ===========================================================================
class FeedForward(nn.Module):
    """Standard 2-layer MLP from 'Attention is All You Need': d -> d_ff -> d
    with GELU activation. We keep it simple (no SwiGLU) for clarity."""

    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff, bias=False)
        self.fc2 = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.fc2(F.gelu(self.fc1(x))))


# ===========================================================================
# Transformer block: pre-norm + attention + residual; pre-norm + FFN + residual
# ===========================================================================
class TransformerBlock(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = MultiHeadSelfAttention(
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            dropout=cfg.dropout,
            use_rope=cfg.use_rope,
        )
        self.norm2 = RMSNorm(cfg.d_model)
        self.ffn = FeedForward(cfg.d_model, cfg.d_ff, cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: Optional[torch.Tensor] = None,
        sin: Optional[torch.Tensor] = None,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # Pre-norm + attention + residual
        h, attn = self.attn(self.norm1(x), cos=cos, sin=sin, return_attn=return_attn)
        x = x + h
        # Pre-norm + FFN + residual
        x = x + self.ffn(self.norm2(x))
        return x, attn


# ===========================================================================
# TinyTransformer: full language model
# ===========================================================================
class TinyTransformer(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.emb_dropout = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model)
        # Tie output projection weights to input embedding (standard LM trick)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.token_emb.weight

        # Precompute RoPE tables and register as non-persistent buffers
        # (won't bloat the checkpoint; they're deterministic anyway)
        if cfg.use_rope:
            head_dim = cfg.d_model // cfg.n_heads
            cos, sin = precompute_rope(head_dim, max_seq_len=cfg.seq_len)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
        else:
            self.rope_cos = None
            self.rope_sin = None

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self, exclude_embedding: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())
        if exclude_embedding:
            n -= self.token_emb.weight.numel()
        return n

    def forward(
        self,
        idx: torch.Tensor,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]]]:
        """
        idx: (B, T) long tensor of token IDs
        returns:
            logits: (B, T, vocab_size)
            attentions: list of length n_layers of (B, H, T, T), or None
        """
        B, T = idx.shape
        assert T <= self.cfg.seq_len, f"sequence too long: {T} > {self.cfg.seq_len}"

        x = self.token_emb(idx)
        x = self.emb_dropout(x)

        attentions: List[torch.Tensor] = [] if return_attn else None
        for block in self.blocks:
            x, attn = block(x, cos=self.rope_cos, sin=self.rope_sin, return_attn=return_attn)
            if return_attn:
                attentions.append(attn)

        x = self.final_norm(x)
        logits = self.lm_head(x)
        return logits, attentions

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
    ) -> torch.Tensor:
        """Autoregressive sampling. idx: (B, T_start). Returns (B, T_start + max_new_tokens)."""
        self.eval()
        for _ in range(max_new_tokens):
            # Crop context to seq_len if it grows beyond
            idx_cond = idx[:, -self.cfg.seq_len :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-6)
            if top_k is not None:
                v, _ = torch.topk(logits, k=min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx


# ===========================================================================
# Self-test: build the headline model, push a dummy batch, verify shapes,
# verify the causal mask actually masks future tokens, count params.
# ===========================================================================
if __name__ == "__main__":
    from utils import set_seed, get_device

    set_seed(42)
    cfg = Config()
    device = get_device()
    print(f"Device: {device}")

    model = TinyTransformer(cfg).to(device)
    print(f"Total params       : {model.num_params():,}")
    print(f"Non-embedding params: {model.num_params(exclude_embedding=True):,}")

    # Forward pass
    B, T = 4, cfg.seq_len
    x = torch.randint(0, cfg.vocab_size, (B, T), device=device)
    logits, attn = model(x, return_attn=True)
    print(f"\nlogits shape   : {tuple(logits.shape)}  (expect ({B}, {T}, {cfg.vocab_size}))")
    print(f"# attention layers : {len(attn)}  (expect {cfg.n_layers})")
    print(f"attn[0] shape  : {tuple(attn[0].shape)}  (expect ({B}, {cfg.n_heads}, {T}, {T}))")

    # Causal mask check: row i of attention should be zero for columns > i
    a0 = attn[0][0, 0]  # (T, T) for batch 0, head 0, layer 0
    upper_mass = torch.triu(a0, diagonal=1).sum().item()
    print(f"\nMass in upper triangle of attention (should be ~0): {upper_mass:.3e}")

    # Each row should sum to ~1 (it's a softmax)
    row_sums = a0.sum(dim=-1)
    print(f"Row sums  min/max: {row_sums.min().item():.4f} / {row_sums.max().item():.4f}  (expect ~1.0)")

    # Quick generation smoke test
    seed_ids = torch.randint(0, cfg.vocab_size, (1, 5), device=device)
    out = model.generate(seed_ids, max_new_tokens=10)
    print(f"\nGenerated shape: {tuple(out.shape)}  (expect (1, 15))")
