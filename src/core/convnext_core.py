"""Shared multi-modal ConvNeXt V2 + Global Response Normalization (GRN) recurrent core.

Implements a weight-tied ConvNeXt V2 core inspired by arXiv:2612.37755
("ConvNets Beat Transformers in Parameter-Matched Looped Vision Models") that
operates seamlessly across both:
  - 2D spatial grids (``grid_shape=(H, W)``, ``causal=False``) for RGB images,
    SD-VAE latents, and Mel spectrograms via ``7x7`` depthwise 2D convolutions.
  - 1D causal sequences (``grid_shape=None``, ``causal=True``) for text
    generation via left-padded depthwise 1D convolutions and causal cumulative
    GRN normalization with zero future-token leakage.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GRN(nn.Module):
    """Global Response Normalization with float32 safety and optional causal mode.

    Input:
        x:      ``[B, N, D]`` feature sequence (flattened spatial grid or 1D tokens)
        causal: If ``True``, computes cumulative RMS across ``0..t`` so future
                tokens ``> t`` never influence token ``t``.
    Output:
        y:      ``[B, N, D]`` channel-normalized residual features (identity at init)
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}.")
        self.dim = int(dim)
        self.eps = float(eps)
        self.gamma = nn.Parameter(torch.zeros(1, 1, self.dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, self.dim))

    def forward(self, x: torch.Tensor, *, causal: bool = False) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected 3D tensor [B, N, D] in GRN, got {tuple(x.shape)}.")
        xf = x.float()
        if causal:
            sq_cumsum = torch.cumsum(xf * xf, dim=1)
            counts = torch.arange(
                1, xf.shape[1] + 1, device=xf.device, dtype=torch.float32
            ).view(1, -1, 1)
            gx = torch.sqrt(sq_cumsum / counts + self.eps)
        else:
            gx = torch.sqrt((xf * xf).mean(dim=1, keepdim=True) + self.eps)
        nx = gx / (gx.mean(dim=-1, keepdim=True) + self.eps)
        delta = self.gamma.float() * (xf * nx) + self.beta.float()
        return x + delta.to(dtype=x.dtype)


class AdaLNConvNeXtV2Block(nn.Module):
    """AdaLN-modulated ConvNeXt V2 block supporting 2D spatial grids and 1D causal sequences.

    Input:
        x:          ``[B, N, D]`` token/spatial sequence
        cond:       ``[B, cond_dim]`` conditioning vector (time/class/task/loop step)
        grid_shape: optional ``(H, W)`` such that ``H * W == N`` for 2D depthwise conv
        causal:     if ``True``, uses left-padded 1D depthwise conv and causal GRN
    Output:
        h:          ``[B, N, D]`` updated sequence
    """

    def __init__(
        self,
        d_model: int,
        cond_dim: int | None = None,
        ffn_mult: int = 4,
        kernel_size: int = 7,
        dropout: float = 0.0,
        enable_causal_1d: bool = True,
    ) -> None:
        super().__init__()
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}.")
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be a positive odd integer, got {kernel_size}.")

        self.d_model = int(d_model)
        self.cond_dim = int(cond_dim) if cond_dim is not None else self.d_model
        self.ffn_mult = int(ffn_mult)
        self.kernel_size = int(kernel_size)
        self.enable_causal_1d = bool(enable_causal_1d)

        self.dwconv2d = nn.Conv2d(
            self.d_model,
            self.d_model,
            kernel_size=self.kernel_size,
            padding=self.kernel_size // 2,
            groups=self.d_model,
        )
        self.dwconv1d: nn.Conv1d | None = (
            nn.Conv1d(
                self.d_model,
                self.d_model,
                kernel_size=self.kernel_size,
                padding=0,
                groups=self.d_model,
            )
            if self.enable_causal_1d
            else None
        )

        self.norm = nn.LayerNorm(self.d_model, elementwise_affine=False, eps=1e-6)
        hidden = self.d_model * self.ffn_mult
        self.pwconv1 = nn.Linear(self.d_model, hidden)
        self.act = nn.GELU(approximate="tanh")
        self.grn = GRN(hidden)
        self.drop = nn.Dropout(dropout)
        self.pwconv2 = nn.Linear(hidden, self.d_model)

        self.adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(self.cond_dim, 3 * self.d_model),
        )
        nn.init.zeros_(self.adaLN[1].weight)
        nn.init.zeros_(self.adaLN[1].bias)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        *,
        grid_shape: tuple[int, int] | None = None,
        causal: bool = False,
    ) -> torch.Tensor:
        b, n, d = x.shape
        if grid_shape is not None and not causal:
            h_grid, w_grid = grid_shape
            if h_grid * w_grid != n:
                raise ValueError(
                    f"grid_shape={grid_shape} (product {h_grid * w_grid}) does not match N={n}."
                )
            spatial = x.transpose(1, 2).reshape(b, d, h_grid, w_grid)
            h = self.dwconv2d(spatial).reshape(b, d, n).transpose(1, 2)
        else:
            if self.dwconv1d is None:
                raise ValueError(
                    "1D depthwise conv requested (causal=True or grid_shape=None) "
                    "but block was constructed with enable_causal_1d=False."
                )
            seq = x.transpose(1, 2)  # [B, D, N]
            if causal:
                seq = F.pad(seq, (self.kernel_size - 1, 0))
            else:
                pad = self.kernel_size // 2
                seq = F.pad(seq, (pad, pad))
            h = self.dwconv1d(seq).transpose(1, 2)

        shift, scale, gate = self.adaLN(cond).chunk(3, dim=-1)
        h = self.norm(h) * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        h = self.pwconv1(h)
        h = self.act(h)
        h = self.grn(h, causal=causal)
        h = self.drop(h)
        h = self.pwconv2(h)
        return x + gate.unsqueeze(1) * h


class MultiModalConvNeXtCore(nn.Module):
    """Weight-tied stack of ``AdaLNConvNeXtV2Block``s with loop-step conditioning.

    Input:
        x:          ``[B, N, D]``
        cond:       ``[B, cond_dim]``
        grid_shape: optional ``(H, W)`` for 2D spatial modalities
        causal:     ``True`` for autoregressive 1D text sequences
        step_idx:   optional 1-based recurrent loop index
    Output:
        delta:      ``[B, N, D]`` candidate residual update ``h - x``
    """

    def __init__(
        self,
        d_model: int,
        cond_dim: int | None = None,
        ffn_mult: int = 4,
        core_depth: int = 3,
        kernel_size: int = 7,
        dropout: float = 0.0,
        max_loops: int = 16,
        enable_causal_1d: bool = True,
    ) -> None:
        super().__init__()
        if core_depth < 1:
            raise ValueError(f"core_depth must be >= 1, got {core_depth}.")
        self.d_model = int(d_model)
        self.cond_dim = int(cond_dim) if cond_dim is not None else self.d_model
        self.max_loops = int(max_loops)

        self.blocks = nn.ModuleList(
            [
                AdaLNConvNeXtV2Block(
                    d_model=self.d_model,
                    cond_dim=self.cond_dim,
                    ffn_mult=ffn_mult,
                    kernel_size=kernel_size,
                    dropout=dropout,
                    enable_causal_1d=enable_causal_1d,
                )
                for _ in range(core_depth)
            ]
        )
        self.loop_step_embed = nn.Embedding(self.max_loops + 1, self.cond_dim)
        nn.init.zeros_(self.loop_step_embed.weight)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        *,
        grid_shape: tuple[int, int] | None = None,
        causal: bool = False,
        step_idx: int | None = None,
    ) -> torch.Tensor:
        if step_idx is not None:
            clamped = min(max(int(step_idx), 0), self.max_loops)
            idx_t = torch.tensor(clamped, device=cond.device, dtype=torch.long)
            eff_cond = cond + self.loop_step_embed(idx_t).unsqueeze(0).to(dtype=cond.dtype)
        else:
            eff_cond = cond

        h = x
        for block in self.blocks:
            h = block(h, eff_cond, grid_shape=grid_shape, causal=causal)
        return h - x
