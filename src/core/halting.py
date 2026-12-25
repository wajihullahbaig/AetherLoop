"""Optional dynamic early-exit / entropy halting utilities for recurrent-depth loops."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn


def compute_state_delta_ratio(
    h_prev: torch.Tensor,
    h_curr: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute per-sample relative latent change ``||h_curr - h_prev||_2 / (||h_prev||_2 + eps)``.

    Useful as a modality-agnostic convergence / halting signal across Vision, OCR,
    Image Generation, and Audio.

    Input:
        h_prev: ``[B, ...]``
        h_curr: ``[B, ...]`` (same shape as ``h_prev``)
    Output:
        ratio:  ``[B]`` non-negative convergence ratios
    """
    if h_prev.shape != h_curr.shape:
        raise ValueError(
            f"Shape mismatch: h_prev={tuple(h_prev.shape)} vs h_curr={tuple(h_curr.shape)}."
        )
    b = h_prev.shape[0]
    diff_flat = (h_curr - h_prev).detach().float().reshape(b, -1)
    prev_flat = h_prev.detach().float().reshape(b, -1)
    diff_norm = torch.linalg.vector_norm(diff_flat, ord=2, dim=-1)
    prev_norm = torch.linalg.vector_norm(prev_flat, ord=2, dim=-1)
    return diff_norm / (prev_norm + eps)


def compute_prediction_entropy(logits: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Compute mean normalized Shannon entropy in ``[0, 1]`` along the last vocabulary dim.

    Input:  ``[B, ..., V]`` logits
    Output: ``[B]`` normalized entropy per sample (0 = certain, 1 = uniform)
    """
    vocab_size = logits.shape[-1]
    if vocab_size <= 1:
        return torch.zeros(logits.shape[0], device=logits.device, dtype=torch.float32)
    probs = torch.softmax(logits.detach().float(), dim=-1).clamp(min=eps)
    entropy = -(probs * probs.log()).sum(dim=-1)
    norm_entropy = entropy / float(torch.log(torch.tensor(float(vocab_size))).item())
    return norm_entropy.reshape(logits.shape[0], -1).mean(dim=-1)


def select_optimal_loop_depth(
    per_loop_losses: Sequence[float],
    min_relative_gain: float = 0.01,
) -> int:
    """Select the smallest loop depth ``T* in {1..T}`` after which relative loss gain < threshold.

    Args:
        per_loop_losses: Ordered sequence ``[L_1, L_2, ..., L_T]``.
        min_relative_gain: Minimum fractional improvement ``(L_{t-1} - L_t) / L_{t-1}``
            required to justify an extra recurrent pass.

    Returns:
        1-indexed optimal loop count ``T*``.
    """
    if not per_loop_losses:
        raise ValueError("per_loop_losses must be non-empty.")
    best_t = 1
    for t in range(2, len(per_loop_losses) + 1):
        prev_loss = float(per_loop_losses[t - 2])
        curr_loss = float(per_loop_losses[t - 1])
        if prev_loss <= 1e-12:
            break
        rel_gain = (prev_loss - curr_loss) / prev_loss
        if rel_gain >= min_relative_gain:
            best_t = t
        else:
            break
    return best_t


class EntropyHaltingGate(nn.Module):
    """Lightweight learnable halting probability head for Adaptive Computation Time (ACT).

    Input:  ``h: [B, ..., D]`` (``channel_dim=-1``) or ``[B, D, H, W]`` (``channel_dim=1``)
    Output: ``halt_prob: [B]`` scalar halting probability in ``(0, 1)`` per sample
    """

    def __init__(self, hidden_dim: int, channel_dim: int = -1, bias_init: float = -2.0) -> None:
        super().__init__()
        self.channel_dim = int(channel_dim)
        self.proj = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.constant_(self.proj.bias, bias_init)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        dim = self.channel_dim if self.channel_dim >= 0 else h.ndim + self.channel_dim
        reduce_dims = tuple(d for d in range(1, h.ndim) if d != dim)
        pooled = h.mean(dim=reduce_dims) if reduce_dims else h  # [B, D]
        return torch.sigmoid(self.proj(pooled)).squeeze(-1)  # [B]
