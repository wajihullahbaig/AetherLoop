"""Lightweight native-PyTorch Per-Loop LoRA adapter (zero external ``peft`` dependency).

Designed for retrofitting pretrained Transformers into relaxed recursive / looped
models (e.g. ``LoopedT5Seq2Seq``): base weights stay frozen/untouched while each
loop pass ``t in {1, ..., max_loops}`` receives a tiny zero-initialized low-rank
steering adapter ``B_t @ A_t`` so loop pass ``t = 1`` is strictly identical to the
pretrained backbone at initialization.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PerLoopLoRALinear(nn.Module):
    """Wraps an ``nn.Linear`` with loop-indexed low-rank adapters ``(A_t, B_t)``.

    Input:  ``[..., in_features]``
    Output: ``[..., out_features]`` = ``base(x) + (alpha / rank) * B_t(A_t(drop(x)))``
    """

    def __init__(
        self,
        base_linear: nn.Linear,
        rank: int = 8,
        alpha: float = 16.0,
        max_loops: int = 16,
        dropout: float = 0.0,
        freeze_base: bool = True,
    ) -> None:
        super().__init__()
        if rank < 1:
            raise ValueError(f"LoRA rank must be >= 1, got {rank}.")
        if max_loops < 1:
            raise ValueError(f"max_loops must be >= 1, got {max_loops}.")

        self.base = base_linear
        self.in_features = int(base_linear.in_features)
        self.out_features = int(base_linear.out_features)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)
        self.max_loops = int(max_loops)
        self.active_loop: int = 1
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        if freeze_base:
            for p in self.base.parameters():
                p.requires_grad = False

        dtype = base_linear.weight.dtype
        device = base_linear.weight.device
        # Index 0 is reserved (disabled); indices 1..max_loops hold per-loop adapters.
        self.lora_A = nn.Parameter(
            torch.empty((self.max_loops + 1, self.rank, self.in_features), dtype=dtype, device=device)
        )
        self.lora_B = nn.Parameter(
            torch.zeros((self.max_loops + 1, self.out_features, self.rank), dtype=dtype, device=device)
        )
        for idx in range(self.max_loops + 1):
            nn.init.kaiming_uniform_(self.lora_A[idx], a=math.sqrt(5.0))
        nn.init.zeros_(self.lora_A[0])

    def set_active_loop(self, loop_idx: int) -> None:
        """Select adapter slot for recurrent pass ``loop_idx`` (0 disables LoRA)."""
        self.active_loop = min(max(int(loop_idx), 0), self.max_loops)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        if self.active_loop == 0:
            return base_out
        idx = self.active_loop
        a = self.lora_A[idx].to(dtype=x.dtype)
        b = self.lora_B[idx].to(dtype=x.dtype)
        delta = F.linear(F.linear(self.drop(x), a), b) * self.scaling
        return base_out + delta
