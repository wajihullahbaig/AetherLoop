"""Looped Multi-Scale U-Net Flow-Matching (LoopedUNet-FM) with Time-Gated Classical Priors.

Replaces the flat ``patch_size=4`` bottleneck of ``ImageLoopDiT`` on raw 32x32 RGB
pixels with full-resolution multi-scale skip connections (32 -> 16 -> 8 -> 16 -> 32)
while preserving AetherLoop's core thesis:
  1. Weight-tied ``LoopedBlock`` bottleneck Core invoked ``T`` times with
     ``pass_step_index=True`` (learnable loop-depth embedding).
  2. Frozen differentiable **time-gated multi-scale priors** (Gaussian low-pass,
     Laplacian detail, Sobel magnitude, and CoordConv ``(x, y, r)``) whose per-band
     weights are modulated by continuous time ``t`` so early noisy steps rely on
     coarse geometry/color and late steps ``t -> 1`` activate sharp edge cues.
  3. Deep Supervision across every internal loop depth ``k = 1..T``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.core import LoopedBlock
from src.core.looped_block import GateMode, InjectionMode
from src.models.image_loop_dit import LabelEmbedder, TimestepEmbedder
from src.priors import SobelFilter


def _safe_group_norm(channels: int, max_groups: int = 8) -> nn.GroupNorm:
    groups = min(max_groups, channels)
    while channels % groups != 0 and groups > 1:
        groups -= 1
    return nn.GroupNorm(groups, channels, eps=1e-6)


class TimeGatedMultiScalePrior(nn.Module):
    """Frozen multi-scale spatial/frequency priors gated smoothly by flow time ``t``.

    Produces channels:
      - CoordConv ``(x, y, r)`` (3 ch) — spatial grounding (sky vs. ground, centered objects)
      - Coarse Gaussian low-pass RGB (3 ch) — smooth global color/layout under heavy noise
      - Mid-band Difference-of-Gaussians luminance (1 ch) — object silhouettes
      - Sobel edge magnitude (1 ch) — sharp boundaries (gated up as ``t -> 1``)
      - High-frequency Laplacian luminance (1 ch) — fine texture (gated up as ``t -> 1``)
    Total: ``9`` frozen channels modulated by ``sigmoid(MLP(cond))``.
    """

    OUT_CHANNELS: int = 9

    def __init__(self, cond_dim: int) -> None:
        super().__init__()
        self.sobel = SobelFilter()
        k5 = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], dtype=torch.float32)
        g5 = torch.outer(k5, k5)
        g5 = g5 / g5.sum()
        self.register_buffer("gauss5", g5.view(1, 1, 5, 5))

        lap = torch.tensor(
            [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
            dtype=torch.float32,
        )
        self.register_buffer("lap_kernel", lap.view(1, 1, 3, 3))

        # Tiny learnable per-band gate conditioned on time + class embedding.
        self.gate_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, self.OUT_CHANNELS),
        )
        nn.init.zeros_(self.gate_mlp[1].weight)
        # Mildly favor CoordConv + low-pass initially; edge bands open up during training.
        init_bias = torch.tensor([0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.0, -0.5, -0.5])
        with torch.no_grad():
            self.gate_mlp[1].bias.copy_(init_bias)

    @staticmethod
    def _coords(b: int, h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        ys = torch.linspace(-1.0, 1.0, steps=h, device=device, dtype=torch.float32)
        xs = torch.linspace(-1.0, 1.0, steps=w, device=device, dtype=torch.float32)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        r = torch.sqrt(gx * gx + gy * gy)
        coords = torch.stack([gx, gy, r], dim=0).unsqueeze(0).expand(b, 3, h, w)
        return coords.to(dtype=dtype)

    def forward(self, x_t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        orig_dtype = x_t.dtype
        b, c, h, w = x_t.shape
        xf = x_t.float()

        with torch.no_grad():
            coords = self._coords(b, h, w, x_t.device, torch.float32)
            # Low-pass RGB (reflect padded 5x5 Gaussian, applied depthwise)
            g5 = self.gauss5.to(device=xf.device, dtype=torch.float32)
            g5_rgb = g5.expand(c, 1, 5, 5)
            pad_mode = "reflect" if (h > 2 and w > 2) else "replicate"
            low_rgb = F.conv2d(F.pad(xf, (2, 2, 2, 2), mode=pad_mode), g5_rgb, groups=c)
            if c == 1:
                low_rgb = low_rgb.repeat(1, 3, 1, 1)
            elif c > 3:
                low_rgb = low_rgb[:, :3]

            # Luminance for DoG, Sobel, Laplacian
            if c >= 3:
                lum = 0.2989 * xf[:, 0:1] + 0.5870 * xf[:, 1:2] + 0.1140 * xf[:, 2:3]
                lum_low = 0.2989 * low_rgb[:, 0:1] + 0.5870 * low_rgb[:, 1:2] + 0.1140 * low_rgb[:, 2:3]
            else:
                lum = xf[:, 0:1]
                lum_low = low_rgb[:, 0:1]

            dog = lum - lum_low
            sobel_mag = self.sobel(xf)[:, 2:3]
            lap_pad = "reflect" if (h > 1 and w > 1) else "replicate"
            lap_resp = F.conv2d(
                F.pad(lum, (1, 1, 1, 1), mode=lap_pad),
                self.lap_kernel.to(device=xf.device, dtype=torch.float32),
            )
            priors = torch.cat([coords, low_rgb, dog, sobel_mag, lap_resp], dim=1)  # [B, 9, H, W]

        gates = torch.sigmoid(self.gate_mlp(cond)).float().view(b, self.OUT_CHANNELS, 1, 1)
        return (priors * gates).to(dtype=orig_dtype)


class AdaGNResBlock(nn.Module):
    """Residual Conv block with Adaptive GroupNorm (scale + shift) conditioning."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        cond_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = _safe_group_norm(in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = _safe_group_norm(out_channels)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0.0 else nn.Identity()
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.cond_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, 2 * out_channels),
        )
        nn.init.zeros_(self.cond_proj[1].weight)
        nn.init.zeros_(self.cond_proj[1].bias)
        self.skip = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.act(self.norm1(x)))
        scale, shift = self.cond_proj(cond).chunk(2, dim=-1)
        h = self.norm2(h) * (1.0 + scale.unsqueeze(-1).unsqueeze(-1)) + shift.unsqueeze(-1).unsqueeze(-1)
        h = self.conv2(self.dropout(self.act(h)))
        return h + self.skip(x)


class SpatialSelfAttention2d(nn.Module):
    """Multi-head spatial self-attention over ``[B, C, H, W]`` feature maps."""

    def __init__(self, channels: int, num_heads: int = 4) -> None:
        super().__init__()
        self.norm = _safe_group_norm(channels)
        self.attn = nn.MultiheadAttention(
            embed_dim=channels,
            num_heads=num_heads,
            batch_first=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        seq = self.norm(x).flatten(2).transpose(1, 2)  # [B, H*W, C]
        out, _ = self.attn(seq, seq, seq, need_weights=False)
        return x + out.transpose(1, 2).view(b, c, h, w)


class LoopedBottleneckCore(nn.Module):
    """Weight-tied U-Net bottleneck invoked ``T`` times with learnable loop-step embedding.

    Input:  ``[B, C, H/4, W/4]``
    Output: ``delta: [B, C, H/4, W/4]`` for ``LoopedBlock``'s ``GatedResidualUpdate``
    """

    def __init__(
        self,
        channels: int,
        cond_dim: int,
        num_heads: int = 4,
        max_loops: int = 8,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.loop_step_embed = nn.Embedding(max_loops + 1, cond_dim)
        self.res1 = AdaGNResBlock(channels, channels, cond_dim, dropout=dropout)
        self.attn = SpatialSelfAttention2d(channels, num_heads=num_heads)
        self.res2 = AdaGNResBlock(channels, channels, cond_dim, dropout=dropout)

    def forward(self, x: torch.Tensor, cond: torch.Tensor, step_idx: int = 1) -> torch.Tensor:
        idx = min(max(int(step_idx), 0), self.loop_step_embed.num_embeddings - 1)
        step_vec = self.loop_step_embed.weight[idx].unsqueeze(0).to(dtype=cond.dtype)
        c_step = cond + step_vec
        h = self.res1(x, c_step)
        h = self.attn(h)
        h = self.res2(h, c_step)
        return h - x


@dataclass
class LoopedUNetFMOutput:
    """Outputs of a single denoising step of ``LoopedUNetFM``."""

    final_velocity: torch.Tensor          # [B, C, H, W]
    loop_velocities: list[torch.Tensor]   # [v_1, ..., v_T]


class LoopedUNetFM(nn.Module):
    """Multi-scale U-Net Flow-Matching model with weight-tied ``LoopedBlock`` bottleneck.

    Input:
        x_t:    ``[B, C, H, W]`` noisy RGB image at time ``t in [0, 1]``
        t:      ``[B]`` continuous time in ``[0, 1]``
        labels: ``[B]`` int64 class labels
    Output:
        ``LoopedUNetFMOutput`` with per-loop velocities ``[B, C, H, W]``
    """

    def __init__(
        self,
        in_channels: int = 3,
        image_size: int = 32,
        base_channels: int = 64,
        cond_dim: int = 256,
        num_heads: int = 4,
        default_num_loops: int = 4,
        num_classes: int = 10,
        class_dropout_prob: float = 0.1,
        dropout: float = 0.1,
        use_time_gated_priors: bool = True,
        injection_mode: InjectionMode = "add",
        gate_mode: GateMode = "residual",
        gate_bias_init: float = 0.0,
        gradient_checkpointing: bool = False,
        check_finite: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.image_size = int(image_size)
        self.base_channels = int(base_channels)
        self.num_classes = int(num_classes)
        self.default_num_loops = int(default_num_loops)
        self.use_time_gated_priors = bool(use_time_gated_priors)

        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4

        self.time_embed = TimestepEmbedder(d_model=cond_dim)
        self.label_embed = LabelEmbedder(
            num_classes=num_classes,
            d_model=cond_dim,
            dropout_prob=class_dropout_prob,
        )

        self.prior_module: TimeGatedMultiScalePrior | None = (
            TimeGatedMultiScalePrior(cond_dim=cond_dim) if self.use_time_gated_priors else None
        )
        stem_in = in_channels + (TimeGatedMultiScalePrior.OUT_CHANNELS if self.use_time_gated_priors else 0)

        # Prelude: multi-scale encoder (32 -> 16 -> 8) saving skip tensors
        self.stem = nn.Conv2d(stem_in, c1, kernel_size=3, padding=1)
        self.enc1_a = AdaGNResBlock(c1, c1, cond_dim, dropout=dropout)
        self.enc1_b = AdaGNResBlock(c1, c1, cond_dim, dropout=dropout)
        self.down1 = nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1)  # 32 -> 16

        self.enc2_a = AdaGNResBlock(c2, c2, cond_dim, dropout=dropout)
        self.enc2_attn = SpatialSelfAttention2d(c2, num_heads=num_heads)
        self.enc2_b = AdaGNResBlock(c2, c2, cond_dim, dropout=dropout)
        self.down2 = nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1)  # 16 -> 8

        # Anchor projection for time-gated classical priors at bottleneck resolution (8x8)
        self.bottleneck_prior_proj: nn.Conv2d | None = (
            nn.Conv2d(TimeGatedMultiScalePrior.OUT_CHANNELS, c3, kernel_size=1)
            if self.use_time_gated_priors
            else None
        )

        # Shared weight-tied LoopedBlock at 8x8 bottleneck
        bottleneck_core = LoopedBottleneckCore(
            channels=c3,
            cond_dim=cond_dim,
            num_heads=num_heads,
            max_loops=8,
            dropout=dropout,
        )
        self.loop_engine = LoopedBlock(
            prelude=nn.Identity(),
            core=bottleneck_core,
            coda=nn.Identity(),
            hidden_dim=c3,
            default_num_loops=default_num_loops,
            channel_dim=1,
            anchor_dim=c3,
            injection_mode=injection_mode,
            inject_prelude=True,
            gate_mode=gate_mode,
            gate_bias_init=gate_bias_init,
            pass_step_index=True,
            gradient_checkpointing=gradient_checkpointing,
            check_finite=check_finite,
        )

        # Coda: multi-scale decoder (8 -> 16 -> 32) fusing encoder skip features
        self.dec2_a = AdaGNResBlock(c3 + c2, c2, cond_dim, dropout=dropout)
        self.dec2_attn = SpatialSelfAttention2d(c2, num_heads=num_heads)
        self.dec2_b = AdaGNResBlock(c2, c2, cond_dim, dropout=dropout)

        self.dec1_a = AdaGNResBlock(c2 + c1, c1, cond_dim, dropout=dropout)
        self.dec1_b = AdaGNResBlock(c1, c1, cond_dim, dropout=dropout)
        self.out_norm = _safe_group_norm(c1)
        self.out_conv = nn.Conv2d(c1, in_channels, kernel_size=3, padding=1)
        nn.init.normal_(self.out_conv.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.out_conv.bias)

    @property
    def core(self) -> nn.Module:
        """Expose the weight-tied recurrent bottleneck core for grad-norm monitoring."""
        return self.loop_engine.core

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> LoopedUNetFM:
        m_cfg = config.get("model", {})
        n_cfg = config.get("numerics", {})
        return cls(
            in_channels=int(m_cfg.get("in_channels", 3)),
            image_size=int(m_cfg.get("image_size", 32)),
            base_channels=int(m_cfg.get("base_channels", 64)),
            cond_dim=int(m_cfg.get("cond_dim", 256)),
            num_heads=int(m_cfg.get("num_heads", 4)),
            default_num_loops=int(m_cfg.get("num_loops", 4)),
            num_classes=int(m_cfg.get("num_classes", 10)),
            class_dropout_prob=float(m_cfg.get("class_dropout_prob", 0.1)),
            dropout=float(m_cfg.get("dropout", 0.1)),
            use_time_gated_priors=bool(m_cfg.get("use_time_gated_priors", True)),
            injection_mode=m_cfg.get("injection_mode", "add"),
            gate_mode=m_cfg.get("gate_mode", "residual"),
            gate_bias_init=float(m_cfg.get("gate_bias_init", 0.0)),
            gradient_checkpointing=bool(m_cfg.get("gradient_checkpointing", False)),
            check_finite=bool(n_cfg.get("check_finite_activations", False)),
        )

    def _decode(
        self,
        h_bot: torch.Tensor,
        skip2: torch.Tensor,
        skip1: torch.Tensor,
        cond: torch.Tensor,
    ) -> torch.Tensor:
        u2 = F.interpolate(h_bot, size=skip2.shape[2:], mode="nearest")
        d2 = self.dec2_a(torch.cat([u2, skip2], dim=1), cond)
        d2 = self.dec2_attn(d2)
        d2 = self.dec2_b(d2, cond)

        u1 = F.interpolate(d2, size=skip1.shape[2:], mode="nearest")
        d1 = self.dec1_a(torch.cat([u1, skip1], dim=1), cond)
        d1 = self.dec1_b(d1, cond)
        return self.out_conv(F.silu(self.out_norm(d1)))

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        labels: torch.Tensor,
        *,
        num_loops: int | None = None,
        return_all_outputs: bool = True,
        force_drop_mask: torch.Tensor | None = None,
    ) -> LoopedUNetFMOutput:
        cond = self.time_embed(t) + self.label_embed(labels, force_drop_mask=force_drop_mask)

        priors_full: torch.Tensor | None = None
        if self.prior_module is not None:
            priors_full = self.prior_module(x_t, cond)
            stem_in = torch.cat([x_t, priors_full], dim=1)
        else:
            stem_in = x_t

        # Encode with multi-scale skips
        h1 = self.enc1_b(self.enc1_a(self.stem(stem_in), cond), cond)      # [B, C1, H, W]
        h2 = self.enc2_a(self.down1(h1), cond)                             # [B, C2, H/2, W/2]
        h2 = self.enc2_b(self.enc2_attn(h2), cond)
        h_bot_in = self.down2(h2)                                          # [B, C3, H/4, W/4]

        anchor: torch.Tensor | None = None
        if priors_full is not None and self.bottleneck_prior_proj is not None:
            p_low = F.interpolate(priors_full, size=h_bot_in.shape[2:], mode="bilinear", align_corners=False)
            anchor = self.bottleneck_prior_proj(p_low)

        looped = self.loop_engine(
            h_bot_in,
            num_loops=num_loops,
            anchor=anchor,
            return_all_outputs=False,
            return_hidden_states=return_all_outputs,
            core_kwargs={"cond": cond},
        )
        states = looped.hidden_states if return_all_outputs else [looped.final_output]
        loop_vels = [self._decode(s, h2, h1, cond) for s in states]
        return LoopedUNetFMOutput(final_velocity=loop_vels[-1], loop_velocities=loop_vels)

    @torch.no_grad()
    def sample(
        self,
        labels: torch.Tensor,
        *,
        num_steps: int = 32,
        num_loops: int | None = None,
        cfg_scale: float = 1.5,
        sampler: str = "heun",
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Generate crisp RGB images in ``[-1, 1]`` via Euler or 2nd-order Heun ODE."""
        b = labels.shape[0]
        device = labels.device
        x = (
            torch.randn((b, self.in_channels, self.image_size, self.image_size), device=device)
            if noise is None
            else noise.clone().to(device)
        )
        dt = 1.0 / float(num_steps)
        null_labels = torch.full_like(labels, fill_value=self.label_embed.null_class_id)

        def _guided_v(state: torch.Tensor, t_val: float) -> torch.Tensor:
            t_tensor = torch.full((b,), fill_value=t_val, device=device, dtype=torch.float32)
            v_cond = self.forward(
                state, t_tensor, labels, num_loops=num_loops, return_all_outputs=False
            ).final_velocity
            if cfg_scale > 1.0:
                v_uncond = self.forward(
                    state, t_tensor, null_labels, num_loops=num_loops, return_all_outputs=False
                ).final_velocity
                return v_uncond + cfg_scale * (v_cond - v_uncond)
            return v_cond

        for step_idx in range(num_steps):
            t_val = float(step_idx) / float(num_steps)
            v1 = _guided_v(x, t_val)
            if sampler == "heun" and step_idx < num_steps - 1:
                x_pred = x + dt * v1
                v2 = _guided_v(x_pred, min(1.0, t_val + dt))
                x = x + 0.5 * dt * (v1 + v2)
            else:
                x = x + dt * v1
        return x.clamp(-1.0, 1.0)

    @torch.no_grad()
    def sample_with_loop_progression(
        self,
        labels: torch.Tensor,
        *,
        num_steps: int = 32,
        num_loops: int | None = None,
        cfg_scale: float = 1.5,
        sampler: str = "heun",
        inspect_step: int | None = None,
        noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Sample RGB images and capture per-loop ``x_hat_1^(k)`` estimates at ``inspect_step``."""
        b = labels.shape[0]
        device = labels.device
        x = (
            torch.randn((b, self.in_channels, self.image_size, self.image_size), device=device)
            if noise is None
            else noise.clone().to(device)
        )
        dt = 1.0 / float(num_steps)
        null_labels = torch.full_like(labels, fill_value=self.label_embed.null_class_id)
        target_step = (num_steps // 2) if inspect_step is None else max(0, min(num_steps - 1, inspect_step))
        loop_ests: list[torch.Tensor] = []

        for step_idx in range(num_steps):
            t_val = float(step_idx) / float(num_steps)
            t_tensor = torch.full((b,), fill_value=t_val, device=device, dtype=torch.float32)
            capture = step_idx == target_step
            cond_out = self.forward(x, t_tensor, labels, num_loops=num_loops, return_all_outputs=capture)
            if cfg_scale > 1.0:
                uncond_out = self.forward(x, t_tensor, null_labels, num_loops=num_loops, return_all_outputs=capture)
                v1 = uncond_out.final_velocity + cfg_scale * (cond_out.final_velocity - uncond_out.final_velocity)
                if capture:
                    for v_u, v_c in zip(uncond_out.loop_velocities, cond_out.loop_velocities):
                        vk = v_u + cfg_scale * (v_c - v_u)
                        loop_ests.append((x + (1.0 - t_val) * vk).clamp(-1.0, 1.0).detach().cpu())
            else:
                v1 = cond_out.final_velocity
                if capture:
                    for vk in cond_out.loop_velocities:
                        loop_ests.append((x + (1.0 - t_val) * vk).clamp(-1.0, 1.0).detach().cpu())

            if sampler == "heun" and step_idx < num_steps - 1:
                x_pred = x + dt * v1
                t_next = torch.full((b,), fill_value=min(1.0, t_val + dt), device=device, dtype=torch.float32)
                v2_c = self.forward(x_pred, t_next, labels, num_loops=num_loops, return_all_outputs=False).final_velocity
                if cfg_scale > 1.0:
                    v2_u = self.forward(x_pred, t_next, null_labels, num_loops=num_loops, return_all_outputs=False).final_velocity
                    v2 = v2_u + cfg_scale * (v2_c - v2_u)
                else:
                    v2 = v2_c
                x = x + 0.5 * dt * (v1 + v2)
            else:
                x = x + dt * v1
        return x.clamp(-1.0, 1.0), loop_ests
