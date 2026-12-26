"""Phase 3C: Iterative Multi-Scale U-Net Flow-Matching (IterativeUNet-FM).

Directly fixes the skip-connection bypass discovered in ``LoopedUNetFM`` (+0.10%
loop gain) by wrapping the **entire** multi-scale U-Net inside the recurrent
loop — mirroring Phase 1 ``VisionIGSL``'s iterative re-warping (+26% loop gain):

At each internal loop step ``k = 1..T``:
  1. Computes ``TimeGatedMultiScalePrior`` on the **previous clean estimate**
     ``x_hat_1^(k-1)`` (initialized to ``x_t`` at ``k = 1``).
  2. Concatenates ``[x_t, x_hat_1^(k-1), priors(x_hat_1^(k-1))]`` and runs the
     **entire weight-tied U-Net** (conditioned on ``cond + loop_step_embed(k)``)
     to predict a refined velocity ``v_k`` (residual over ``v_{k-1}`` for ``k > 1``).
  3. Updates ``x_hat_1^(k) = clamp(x_t + (1 - t) * v_k, -1, 1)`` so loop ``k+1``
     sees cleaner Sobel/Laplacian/DoG contours instead of raw Gaussian noise!

No skip connection can bypass the loop, so 100% of parameters and gradients flow
through every recurrent pass.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.image_loop_dit import LabelEmbedder, TimestepEmbedder
from src.models.looped_unet_fm import (
    AdaGNResBlock,
    SpatialSelfAttention2d,
    TimeGatedMultiScalePrior,
    _safe_group_norm,
)


class _SharedUNetStep(nn.Module):
    """Single weight-tied multi-scale U-Net step invoked iteratively for ``k = 1..T``."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        base_channels: int,
        cond_dim: int,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4

        self.stem = nn.Conv2d(in_channels, c1, kernel_size=3, padding=1)
        self.enc1_a = AdaGNResBlock(c1, c1, cond_dim, dropout=dropout)
        self.enc1_b = AdaGNResBlock(c1, c1, cond_dim, dropout=dropout)
        self.down1 = nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1)

        self.enc2_a = AdaGNResBlock(c2, c2, cond_dim, dropout=dropout)
        self.enc2_attn = SpatialSelfAttention2d(c2, num_heads=num_heads)
        self.enc2_b = AdaGNResBlock(c2, c2, cond_dim, dropout=dropout)
        self.down2 = nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1)

        self.bot_a = AdaGNResBlock(c3, c3, cond_dim, dropout=dropout)
        self.bot_attn = SpatialSelfAttention2d(c3, num_heads=num_heads)
        self.bot_b = AdaGNResBlock(c3, c3, cond_dim, dropout=dropout)

        self.dec2_a = AdaGNResBlock(c3 + c2, c2, cond_dim, dropout=dropout)
        self.dec2_attn = SpatialSelfAttention2d(c2, num_heads=num_heads)
        self.dec2_b = AdaGNResBlock(c2, c2, cond_dim, dropout=dropout)

        self.dec1_a = AdaGNResBlock(c2 + c1, c1, cond_dim, dropout=dropout)
        self.dec1_b = AdaGNResBlock(c1, c1, cond_dim, dropout=dropout)

        self.out_norm = _safe_group_norm(c1)
        self.out_conv = nn.Conv2d(c1, out_channels, kernel_size=3, padding=1)
        nn.init.normal_(self.out_conv.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, inp: torch.Tensor, cond: torch.Tensor, return_bottleneck: bool = False):
        h1 = self.enc1_b(self.enc1_a(self.stem(inp), cond), cond)
        h2 = self.enc2_b(self.enc2_attn(self.enc2_a(self.down1(h1), cond)), cond)
        hb = self.bot_b(self.bot_attn(self.bot_a(self.down2(h2), cond)), cond)

        u2 = F.interpolate(hb, size=h2.shape[2:], mode="nearest")
        d2 = self.dec2_b(self.dec2_attn(self.dec2_a(torch.cat([u2, h2], dim=1), cond)), cond)

        u1 = F.interpolate(d2, size=h1.shape[2:], mode="nearest")
        d1 = self.dec1_b(self.dec1_a(torch.cat([u1, h1], dim=1), cond), cond)
        vel = self.out_conv(F.silu(self.out_norm(d1)))
        if return_bottleneck:
            return vel, hb
        return vel


@dataclass
class IterativeUNetFMOutput:
    """Outputs of a single denoising step of ``IterativeUNetFM``."""

    final_velocity: torch.Tensor
    loop_velocities: list[torch.Tensor]
    repa_features: torch.Tensor | None = None


class IterativeUNetFM(nn.Module):
    """Full-network weight-tied U-Net loop with clean-estimate classical prior feedback.

    Input:
        x_t:    ``[B, C, H, W]`` noisy image at continuous time ``t in [0, 1]``
        t:      ``[B]`` continuous time in ``[0, 1]``
        labels: ``[B]`` int64 class labels
    Output:
        ``IterativeUNetFMOutput`` with ``final_velocity`` and ``loop_velocities``
    """

    def __init__(
        self,
        in_channels: int = 3,
        image_size: int = 32,
        base_channels: int = 64,
        cond_dim: int = 256,
        num_heads: int = 4,
        default_num_loops: int = 3,
        max_loops: int = 8,
        num_classes: int = 10,
        class_dropout_prob: float = 0.1,
        dropout: float = 0.1,
        use_time_gated_priors: bool = True,
        clamp_range: float | None = 1.0,
        est_clamp_range: float | None = 2.0,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.image_size = int(image_size)
        self.base_channels = int(base_channels)
        self.num_classes = int(num_classes)
        self.default_num_loops = int(default_num_loops)
        self.use_time_gated_priors = bool(use_time_gated_priors)
        self.clamp_range = None if clamp_range is None else float(clamp_range)
        self.est_clamp_range = None if est_clamp_range is None else float(est_clamp_range)

        self.time_embed = TimestepEmbedder(d_model=cond_dim)
        self.label_embed = LabelEmbedder(
            num_classes=num_classes,
            d_model=cond_dim,
            dropout_prob=class_dropout_prob,
        )
        self.loop_step_embed = nn.Embedding(max_loops + 1, cond_dim)
        # Learnable step gate scales residual refinement across k = 2..T
        self.refine_scale = nn.Parameter(torch.full((max_loops + 1,), 0.5))

        self.prior_module: TimeGatedMultiScalePrior | None = (
            TimeGatedMultiScalePrior(cond_dim=cond_dim) if self.use_time_gated_priors else None
        )
        prior_ch = TimeGatedMultiScalePrior.OUT_CHANNELS if self.use_time_gated_priors else 0
        # Inputs at each loop: [x_t (C), x_hat_prev (C), priors(x_hat_prev) (P)]
        step_in_ch = 2 * in_channels + prior_ch

        self.unet_core = _SharedUNetStep(
            in_channels=step_in_ch,
            out_channels=in_channels,
            base_channels=base_channels,
            cond_dim=cond_dim,
            num_heads=num_heads,
            dropout=dropout,
        )

    @property
    def core(self) -> nn.Module:
        """Expose the entire weight-tied U-Net core for grad-norm monitoring."""
        return self.unet_core

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> IterativeUNetFM:
        m_cfg = config.get("model", {})
        return cls(
            in_channels=int(m_cfg.get("in_channels", 3)),
            image_size=int(m_cfg.get("image_size", 32)),
            base_channels=int(m_cfg.get("base_channels", 64)),
            cond_dim=int(m_cfg.get("cond_dim", 256)),
            num_heads=int(m_cfg.get("num_heads", 4)),
            default_num_loops=int(m_cfg.get("num_loops", 3)),
            num_classes=int(m_cfg.get("num_classes", 10)),
            class_dropout_prob=float(m_cfg.get("class_dropout_prob", 0.1)),
            dropout=float(m_cfg.get("dropout", 0.1)),
            use_time_gated_priors=bool(m_cfg.get("use_time_gated_priors", True)),
            clamp_range=m_cfg.get("clamp_range", 1.0),
            est_clamp_range=m_cfg.get("est_clamp_range", 2.0),
        )

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        labels: torch.Tensor,
        *,
        num_loops: int | None = None,
        return_all_outputs: bool = True,
        return_repa_feat: bool = False,
        repa_loop_idx: int = 2,
        force_drop_mask: torch.Tensor | None = None,
    ) -> IterativeUNetFMOutput:
        steps = self.default_num_loops if num_loops is None else int(num_loops)
        b = x_t.shape[0]
        cond = self.time_embed(t) + self.label_embed(labels, force_drop_mask=force_drop_mask)
        t_view = t.to(dtype=x_t.dtype).view(b, 1, 1, 1)

        # Initialize feedback state with x_t at loop 1; updated to x_hat_1^(k) thereafter.
        x_est = x_t
        v_curr = torch.zeros_like(x_t)
        loop_vels: list[torch.Tensor] = []
        repa_feat: torch.Tensor | None = None
        target_repa_k = min(max(1, int(repa_loop_idx)), steps)

        for k in range(1, steps + 1):
            idx = min(k, self.loop_step_embed.num_embeddings - 1)
            c_k = cond + self.loop_step_embed.weight[idx].unsqueeze(0).to(dtype=cond.dtype)

            if self.prior_module is not None:
                priors_k = self.prior_module(x_est, c_k)
                step_inp = torch.cat([x_t, x_est, priors_k], dim=1)
            else:
                step_inp = torch.cat([x_t, x_est], dim=1)

            capture_feat = return_repa_feat and (k == target_repa_k)
            if capture_feat:
                delta_v, repa_feat = self.unet_core(step_inp, c_k, return_bottleneck=True)
            else:
                delta_v = self.unet_core(step_inp, c_k)
            if k == 1:
                v_curr = delta_v
            else:
                v_curr = v_curr + self.refine_scale[idx].to(dtype=delta_v.dtype) * delta_v

            # Feed refined clean-image/latent estimate back into the next loop!
            x_est = x_t + (1.0 - t_view) * v_curr
            if self.est_clamp_range is not None:
                x_est = x_est.clamp(-self.est_clamp_range, self.est_clamp_range)

            if return_all_outputs or k == steps:
                loop_vels.append(v_curr)

        return IterativeUNetFMOutput(
            final_velocity=loop_vels[-1],
            loop_velocities=loop_vels,
            repa_features=repa_feat,
        )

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
        """Generate RGB images in ``[-1, 1]`` via Euler or 2nd-order Heun ODE."""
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
        if self.clamp_range is not None:
            return x.clamp(-self.clamp_range, self.clamp_range)
        return x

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
                        est_k = x + (1.0 - t_val) * vk
                        if self.clamp_range is not None:
                            est_k = est_k.clamp(-self.clamp_range, self.clamp_range)
                        loop_ests.append(est_k.detach().cpu())
            else:
                v1 = cond_out.final_velocity
                if capture:
                    for vk in cond_out.loop_velocities:
                        est_k = x + (1.0 - t_val) * vk
                        if self.clamp_range is not None:
                            est_k = est_k.clamp(-self.clamp_range, self.clamp_range)
                        loop_ests.append(est_k.detach().cpu())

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
        if self.clamp_range is not None:
            return x.clamp(-self.clamp_range, self.clamp_range), loop_ests
        return x, loop_ests
