"""Phase 3H: Looped ConvNeXt V2 Flow-Matching (LoopedConvNeXt-FM).

Drop-in convolutional counterpart to ``ImageLoopDiT`` and ``IterativeUNetFM``,
inspired by arXiv:2612.37755 ("ConvNets Beat Transformers in Parameter-Matched
Looped Vision Models"). Reuses ``src.core.LoopedBlock`` and
``src.core.MultiModalConvNeXtCore`` (``7x7`` depthwise Conv2d + GRN + AdaLN +
loop-step embeddings) to expand the effective receptive field organically across
``T`` recurrent passes with zero extra parameters and zero attention overhead.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from src.core import AdaLNConvNeXtV2Block, LoopedBlock, MultiModalConvNeXtCore
from src.core.looped_block import GateMode, InjectionMode
from src.models.image_loop_dit import (
    LabelEmbedder,
    PatchEmbedPrelude,
    SmoothUnpatchifyCoda,
    TimestepEmbedder,
    UnpatchifyCoda,
)


@dataclass
class LoopedConvNeXtFMOutput:
    """Outputs from a single denoising step of ``LoopedConvNeXtFM``."""

    final_velocity: torch.Tensor          # [B, C, H, W]
    loop_velocities: list[torch.Tensor]   # [v_1, ..., v_T]
    steps_executed: int = 0


class _StageAwarePrelude(nn.Module):
    """PatchEmbedPrelude followed by optional un-looped AdaLNConvNeXtV2Blocks."""

    def __init__(
        self,
        patch_embed: PatchEmbedPrelude,
        d_model: int,
        depth: int,
        ffn_mult: int,
        kernel_size: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.patch_embed = patch_embed
        self.grid_size = patch_embed.grid_size
        self.blocks = nn.ModuleList(
            [
                AdaLNConvNeXtV2Block(
                    d_model=d_model,
                    cond_dim=d_model,
                    ffn_mult=ffn_mult,
                    kernel_size=kernel_size,
                    dropout=dropout,
                    enable_causal_1d=False,
                )
                for _ in range(depth)
            ]
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        h = self.patch_embed(x)
        if cond is not None and len(self.blocks) > 0:
            gs = (self.grid_size, self.grid_size)
            for block in self.blocks:
                h = block(h, cond, grid_shape=gs, causal=False)
        return h


class _StageAwareCoda(nn.Module):
    """Optional un-looped AdaLNConvNeXtV2Blocks followed by Unpatchify / SmoothUnpatchify."""

    def __init__(
        self,
        unpatch: nn.Module,
        d_model: int,
        grid_size: int,
        depth: int,
        ffn_mult: int,
        kernel_size: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.grid_size = int(grid_size)
        self.blocks = nn.ModuleList(
            [
                AdaLNConvNeXtV2Block(
                    d_model=d_model,
                    cond_dim=d_model,
                    ffn_mult=ffn_mult,
                    kernel_size=kernel_size,
                    dropout=dropout,
                    enable_causal_1d=False,
                )
                for _ in range(depth)
            ]
        )
        self.unpatch = unpatch

    def forward(self, tokens: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        h = tokens
        if cond is not None and len(self.blocks) > 0:
            gs = (self.grid_size, self.grid_size)
            for block in self.blocks:
                h = block(h, cond, grid_shape=gs, causal=False)
        return self.unpatch(h)


class LoopedConvNeXtFM(nn.Module):
    """Looped Flow-Matching ConvNeXt V2 model with drop-in parity to ``ImageLoopDiT``.

    Input:
        x_t:    ``[B, C, H, W]`` noisy image/latent/spectrogram at time ``t in [0, 1]``
        t:      ``[B]`` continuous flow-matching time in ``[0, 1]``
        labels: ``[B]`` int64 class labels (0..num_classes-1, or num_classes for null)
        priors: optional ``[B, prior_channels, H, W]`` classical anchor tensor
    Output:
        ``LoopedConvNeXtFMOutput`` with ``final_velocity`` and ``loop_velocities``
    """

    def __init__(
        self,
        in_channels: int = 4,
        image_size: int = 16,
        patch_size: int = 1,
        d_model: int = 400,
        ffn_mult: int = 4,
        core_depth: int = 3,
        prelude_depth: int = 0,
        coda_depth: int = 0,
        kernel_size: int = 7,
        default_num_loops: int = 4,
        max_loops: int = 16,
        num_classes: int = 102,
        class_dropout_prob: float = 0.2,
        dropout: float = 0.05,
        prior_channels: int = 0,
        use_spatial_refine: bool = False,
        refine_channels: int = 64,
        injection_mode: InjectionMode = "add",
        gate_mode: GateMode = "residual",
        gate_bias_init: float = 0.0,
        gradient_checkpointing: bool = False,
        check_finite: bool = False,
        bptt_steps: int | None = None,
        train_loop_range: tuple[int, int] | None = None,
        clamp_range: float | None = 6.0,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.image_size = int(image_size)
        self.patch_size = int(patch_size)
        self.d_model = int(d_model)
        self.num_classes = int(num_classes)
        self.default_num_loops = int(default_num_loops)
        self.prelude_depth = int(prelude_depth)
        self.coda_depth = int(coda_depth)
        self.clamp_range = None if clamp_range is None else float(clamp_range)

        self.time_embed = TimestepEmbedder(d_model=d_model)
        self.label_embed = LabelEmbedder(
            num_classes=num_classes,
            d_model=d_model,
            dropout_prob=class_dropout_prob,
        )

        patch_prelude = PatchEmbedPrelude(
            in_channels=in_channels,
            image_size=image_size,
            patch_size=patch_size,
            d_model=d_model,
        )
        self.grid_size = patch_prelude.grid_size
        self.prior_embed: PatchEmbedPrelude | None = (
            PatchEmbedPrelude(
                in_channels=prior_channels,
                image_size=image_size,
                patch_size=patch_size,
                d_model=d_model,
            )
            if prior_channels > 0
            else None
        )

        self.stage_prelude = _StageAwarePrelude(
            patch_embed=patch_prelude,
            d_model=d_model,
            depth=self.prelude_depth,
            ffn_mult=ffn_mult,
            kernel_size=kernel_size,
            dropout=dropout,
        )
        unpatch: nn.Module = (
            SmoothUnpatchifyCoda(
                d_model=d_model,
                out_channels=in_channels,
                patch_size=patch_size,
                grid_size=self.grid_size,
                refine_channels=refine_channels,
            )
            if use_spatial_refine
            else UnpatchifyCoda(
                d_model=d_model,
                out_channels=in_channels,
                patch_size=patch_size,
                grid_size=self.grid_size,
            )
        )
        self.stage_coda = _StageAwareCoda(
            unpatch=unpatch,
            d_model=d_model,
            grid_size=self.grid_size,
            depth=self.coda_depth,
            ffn_mult=ffn_mult,
            kernel_size=kernel_size,
            dropout=dropout,
        )

        core = MultiModalConvNeXtCore(
            d_model=d_model,
            cond_dim=d_model,
            ffn_mult=ffn_mult,
            core_depth=core_depth,
            kernel_size=kernel_size,
            dropout=dropout,
            max_loops=max_loops,
            enable_causal_1d=False,
        )
        self.loop_engine = LoopedBlock(
            prelude=nn.Identity(),
            core=core,
            coda=nn.Identity(),
            hidden_dim=d_model,
            default_num_loops=default_num_loops,
            channel_dim=-1,
            anchor_dim=d_model,
            injection_mode=injection_mode,
            inject_prelude=True,
            gate_mode=gate_mode,
            gate_bias_init=gate_bias_init,
            pass_step_index=True,
            gradient_checkpointing=gradient_checkpointing,
            check_finite=check_finite,
            bptt_steps=bptt_steps,
            train_loop_range=train_loop_range,
        )

    @property
    def core(self) -> nn.Module:
        """Expose the weight-tied ConvNeXt V2 core for grad-norm monitoring."""
        return self.loop_engine.core

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> LoopedConvNeXtFM:
        m_cfg = config.get("model", {})
        n_cfg = config.get("numerics", {})
        prior_channels = int(m_cfg.get("prior_channels", 0))
        return cls(
            in_channels=int(m_cfg.get("in_channels", 4)),
            image_size=int(m_cfg.get("image_size", 16)),
            patch_size=int(m_cfg.get("patch_size", 1)),
            d_model=int(m_cfg.get("d_model", 400)),
            ffn_mult=int(m_cfg.get("ffn_mult", 4)),
            core_depth=int(m_cfg.get("core_depth", 3)),
            prelude_depth=int(m_cfg.get("prelude_depth", 0)),
            coda_depth=int(m_cfg.get("coda_depth", 0)),
            kernel_size=int(m_cfg.get("kernel_size", 7)),
            default_num_loops=int(m_cfg.get("num_loops", 4)),
            max_loops=int(m_cfg.get("max_loops", 16)),
            num_classes=int(m_cfg.get("num_classes", 102)),
            class_dropout_prob=float(m_cfg.get("class_dropout_prob", 0.2)),
            dropout=float(m_cfg.get("dropout", 0.05)),
            prior_channels=prior_channels,
            use_spatial_refine=bool(m_cfg.get("use_spatial_refine", False)),
            refine_channels=int(m_cfg.get("refine_channels", 64)),
            injection_mode=m_cfg.get("injection_mode", "add"),
            gate_mode=m_cfg.get("gate_mode", "residual"),
            gate_bias_init=float(m_cfg.get("gate_bias_init", 0.0)),
            gradient_checkpointing=bool(m_cfg.get("gradient_checkpointing", False)),
            check_finite=bool(n_cfg.get("check_finite_activations", False)),
            bptt_steps=m_cfg.get("bptt_steps", None),
            train_loop_range=(
                tuple(m_cfg["train_loop_range"])
                if m_cfg.get("train_loop_range") is not None
                else None
            ),
            clamp_range=m_cfg.get("clamp_range", 6.0),
        )

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        labels: torch.Tensor,
        *,
        priors: torch.Tensor | None = None,
        num_loops: int | None = None,
        halt_threshold: float | None = None,
        min_loops: int = 1,
        return_all_outputs: bool = True,
        force_drop_mask: torch.Tensor | None = None,
    ) -> LoopedConvNeXtFMOutput:
        """Predict Flow-Matching velocity across ``T`` weight-tied ConvNeXt V2 passes."""
        cond = self.time_embed(t) + self.label_embed(labels, force_drop_mask=force_drop_mask)
        anchor: torch.Tensor | None = None
        if priors is not None:
            if self.prior_embed is None:
                raise ValueError(
                    "Received 'priors' tensor but model was initialized with prior_channels=0."
                )
            anchor = self.prior_embed(priors)

        h0 = self.stage_prelude(x_t, cond=cond)
        looped = self.loop_engine(
            h0,
            num_loops=num_loops,
            halt_threshold=halt_threshold,
            min_loops=min_loops,
            anchor=anchor,
            return_all_outputs=False,
            return_hidden_states=return_all_outputs,
            core_kwargs={
                "cond": cond,
                "grid_shape": (self.grid_size, self.grid_size),
                "causal": False,
            },
        )
        if return_all_outputs:
            loop_vels = [self.stage_coda(h, cond=cond) for h in looped.hidden_states]
        else:
            loop_vels = [self.stage_coda(looped.final_output, cond=cond)]
        return LoopedConvNeXtFMOutput(
            final_velocity=loop_vels[-1],
            loop_velocities=loop_vels,
            steps_executed=looped.steps_executed,
        )

    @torch.no_grad()
    def sample(
        self,
        labels: torch.Tensor,
        *,
        num_steps: int = 20,
        num_loops: int | None = None,
        cfg_scale: float = 2.0,
        sampler: str = "euler",
        priors: torch.Tensor | None = None,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Generate samples via Euler or 2nd-order Heun ODE with optional CFG."""
        if num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {num_steps}.")

        b = labels.shape[0]
        device = labels.device
        x = (
            torch.randn(
                (b, self.in_channels, self.image_size, self.image_size),
                device=device,
            )
            if noise is None
            else noise.clone().to(device)
        )
        dt = 1.0 / float(num_steps)
        null_labels = torch.full_like(labels, fill_value=self.label_embed.null_class_id)
        use_cfg = cfg_scale > 1.0

        def _guided_v(state: torch.Tensor, t_val: float) -> torch.Tensor:
            t_tensor = torch.full((b,), fill_value=t_val, device=device, dtype=torch.float32)
            v_cond = self.forward(
                state,
                t_tensor,
                labels,
                priors=priors,
                num_loops=num_loops,
                return_all_outputs=False,
            ).final_velocity
            if use_cfg:
                v_uncond = self.forward(
                    state,
                    t_tensor,
                    null_labels,
                    priors=priors,
                    num_loops=num_loops,
                    return_all_outputs=False,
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
    def sample_adaptive(
        self,
        labels: torch.Tensor,
        *,
        num_steps: int = 32,
        max_loops: int = 4,
        min_loops: int = 1,
        halt_threshold: float = 0.05,
        cfg_scale: float = 3.0,
        sampler: str = "heun",
        priors: torch.Tensor | None = None,
        noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Sample with dynamic convergence-based early-exit halting across ODE steps."""
        if num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {num_steps}.")

        b = labels.shape[0]
        device = labels.device
        x = (
            torch.randn((b, self.in_channels, self.image_size, self.image_size), device=device)
            if noise is None
            else noise.clone().to(device)
        )
        dt = 1.0 / float(num_steps)
        null_labels = torch.full_like(labels, fill_value=self.label_embed.null_class_id)
        use_cfg = cfg_scale > 1.0
        total_passes = 0
        total_calls = 0
        loop_profile: list[float] = []

        def _guided_v(state: torch.Tensor, t_val: float) -> tuple[torch.Tensor, float]:
            nonlocal total_passes, total_calls
            t_tensor = torch.full((b,), fill_value=t_val, device=device, dtype=torch.float32)
            out_c = self.forward(
                state,
                t_tensor,
                labels,
                priors=priors,
                num_loops=max_loops,
                halt_threshold=halt_threshold,
                min_loops=min_loops,
                return_all_outputs=False,
            )
            passes = out_c.steps_executed
            calls = 1
            if use_cfg:
                out_u = self.forward(
                    state,
                    t_tensor,
                    null_labels,
                    priors=priors,
                    num_loops=max_loops,
                    halt_threshold=halt_threshold,
                    min_loops=min_loops,
                    return_all_outputs=False,
                )
                vel = out_u.final_velocity + cfg_scale * (out_c.final_velocity - out_u.final_velocity)
                passes += out_u.steps_executed
                calls += 1
            else:
                vel = out_c.final_velocity
            total_passes += passes
            total_calls += calls
            return vel, float(passes) / float(calls)

        for step_idx in range(num_steps):
            t_val = float(step_idx) / float(num_steps)
            v1, p1 = _guided_v(x, t_val)
            if sampler == "heun" and step_idx < num_steps - 1:
                x_pred = x + dt * v1
                v2, p2 = _guided_v(x_pred, min(1.0, t_val + dt))
                x = x + 0.5 * dt * (v1 + v2)
                loop_profile.append(0.5 * (p1 + p2))
            else:
                x = x + dt * v1
                loop_profile.append(p1)

        if self.clamp_range is not None:
            x = x.clamp(-self.clamp_range, self.clamp_range)
        mean_loops = float(total_passes) / float(max(total_calls, 1))
        savings_pct = (1.0 - mean_loops / float(max(max_loops, 1))) * 100.0
        stats: dict[str, Any] = {
            "mean_loops": mean_loops,
            "total_core_passes": total_passes,
            "total_nfe_calls": total_calls,
            "max_loops": max_loops,
            "halt_threshold": halt_threshold,
            "savings_pct": savings_pct,
            "loop_profile": loop_profile,
        }
        return x, stats

    @torch.no_grad()
    def sample_with_loop_progression(
        self,
        labels: torch.Tensor,
        *,
        num_steps: int = 20,
        num_loops: int | None = None,
        cfg_scale: float = 2.0,
        sampler: str = "euler",
        inspect_step: int | None = None,
        priors: torch.Tensor | None = None,
        noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Sample images and capture per-loop clean estimates ``x_hat_1^(k)`` at ``inspect_step``."""
        b = labels.shape[0]
        device = labels.device
        x = (
            torch.randn(
                (b, self.in_channels, self.image_size, self.image_size),
                device=device,
            )
            if noise is None
            else noise.clone().to(device)
        )
        dt = 1.0 / float(num_steps)
        null_labels = torch.full_like(labels, fill_value=self.label_embed.null_class_id)
        use_cfg = cfg_scale > 1.0
        target_step = (
            (num_steps // 2)
            if inspect_step is None
            else max(0, min(num_steps - 1, inspect_step))
        )
        loop_x1_estimates: list[torch.Tensor] = []

        for step_idx in range(num_steps):
            t_val = float(step_idx) / float(num_steps)
            t_tensor = torch.full((b,), fill_value=t_val, device=device, dtype=torch.float32)
            capture = step_idx == target_step

            cond_out = self.forward(
                x,
                t_tensor,
                labels,
                priors=priors,
                num_loops=num_loops,
                return_all_outputs=capture,
            )
            if use_cfg:
                uncond_out = self.forward(
                    x,
                    t_tensor,
                    null_labels,
                    priors=priors,
                    num_loops=num_loops,
                    return_all_outputs=capture,
                )
                v1 = uncond_out.final_velocity + cfg_scale * (
                    cond_out.final_velocity - uncond_out.final_velocity
                )
                if capture:
                    for v_u, v_c in zip(uncond_out.loop_velocities, cond_out.loop_velocities):
                        v_k = v_u + cfg_scale * (v_c - v_u)
                        x1_est = x + (1.0 - t_val) * v_k
                        if self.clamp_range is not None:
                            x1_est = x1_est.clamp(-self.clamp_range, self.clamp_range)
                        loop_x1_estimates.append(x1_est.detach().cpu())
            else:
                v1 = cond_out.final_velocity
                if capture:
                    for v_k in cond_out.loop_velocities:
                        x1_est = x + (1.0 - t_val) * v_k
                        if self.clamp_range is not None:
                            x1_est = x1_est.clamp(-self.clamp_range, self.clamp_range)
                        loop_x1_estimates.append(x1_est.detach().cpu())

            if sampler == "heun" and step_idx < num_steps - 1:
                x_pred = x + dt * v1
                t_next = torch.full(
                    (b,), fill_value=min(1.0, t_val + dt), device=device, dtype=torch.float32
                )
                v2_c = self.forward(
                    x_pred,
                    t_next,
                    labels,
                    priors=priors,
                    num_loops=num_loops,
                    return_all_outputs=False,
                ).final_velocity
                if use_cfg:
                    v2_u = self.forward(
                        x_pred,
                        t_next,
                        null_labels,
                        priors=priors,
                        num_loops=num_loops,
                        return_all_outputs=False,
                    ).final_velocity
                    v2 = v2_u + cfg_scale * (v2_c - v2_u)
                else:
                    v2 = v2_c
                x = x + 0.5 * dt * (v1 + v2)
            else:
                x = x + dt * v1

        if self.clamp_range is not None:
            return x.clamp(-self.clamp_range, self.clamp_range), loop_x1_estimates
        return x, loop_x1_estimates


def _build_1d_sincos_pos_embed(seq_len: int, d_model: int) -> torch.Tensor:
    """Create fixed 1D sinusoidal positional embeddings ``[1, seq_len, d_model]``."""
    import math

    half = d_model // 2
    pos = torch.arange(seq_len, dtype=torch.float32).unsqueeze(1)
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, dtype=torch.float32) / max(half, 1)
    ).unsqueeze(0)
    args = pos * freqs
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if d_model % 2 == 1:
        emb = torch.nn.functional.pad(emb, (0, 1))
    return emb.unsqueeze(0)


@dataclass
class LoopedConvNeXt1DFMOutput:
    """Outputs from a single denoising step of ``LoopedConvNeXt1DFM``."""

    final_velocity: torch.Tensor          # [B, C, L]
    loop_velocities: list[torch.Tensor]   # [v_1, ..., v_T]
    steps_executed: int = 0


class LoopedConvNeXt1DFM(nn.Module):
    """1D Looped Flow-Matching ConvNeXt V2 for continuous neural audio latents (e.g. EnCodec).

    Input:
        z_t:    ``[B, C, L]`` noisy latent sequence at time ``t in [0, 1]``
        t:      ``[B]`` continuous flow-matching time in ``[0, 1]``
        labels: ``[B]`` int64 class labels (0..num_classes-1, or num_classes for null)
    Output:
        ``LoopedConvNeXt1DFMOutput`` with ``final_velocity`` and ``loop_velocities`` ``[B, C, L]``
    """

    def __init__(
        self,
        in_channels: int = 128,
        seq_len: int = 128,
        d_model: int = 512,
        ffn_mult: int = 4,
        core_depth: int = 4,
        kernel_size: int = 7,
        default_num_loops: int = 4,
        max_loops: int = 16,
        num_classes: int = 50,
        class_dropout_prob: float = 0.15,
        dropout: float = 0.05,
        injection_mode: InjectionMode = "add",
        gate_mode: GateMode = "residual",
        gate_bias_init: float = 0.0,
        gradient_checkpointing: bool = False,
        check_finite: bool = False,
        bptt_steps: int | None = None,
        train_loop_range: tuple[int, int] | None = None,
        clamp_range: float | None = 6.0,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.seq_len = int(seq_len)
        self.d_model = int(d_model)
        self.num_classes = int(num_classes)
        self.default_num_loops = int(default_num_loops)
        self.clamp_range = None if clamp_range is None else float(clamp_range)

        self.time_embed = TimestepEmbedder(d_model=d_model)
        self.label_embed = LabelEmbedder(
            num_classes=num_classes,
            d_model=d_model,
            dropout_prob=class_dropout_prob,
        )

        self.in_proj = nn.Linear(self.in_channels, self.d_model)
        self.register_buffer("pos_embed", _build_1d_sincos_pos_embed(self.seq_len, self.d_model))

        self.out_norm = nn.LayerNorm(self.d_model, eps=1e-6)
        self.out_proj = nn.Linear(self.d_model, self.in_channels)
        nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.out_proj.bias)

        core = MultiModalConvNeXtCore(
            d_model=self.d_model,
            cond_dim=self.d_model,
            ffn_mult=ffn_mult,
            core_depth=core_depth,
            kernel_size=kernel_size,
            dropout=dropout,
            max_loops=max_loops,
            enable_causal_1d=True,
        )
        self.loop_engine = LoopedBlock(
            prelude=nn.Identity(),
            core=core,
            coda=nn.Identity(),
            hidden_dim=self.d_model,
            default_num_loops=default_num_loops,
            channel_dim=-1,
            anchor_dim=self.d_model,
            injection_mode=injection_mode,
            inject_prelude=True,
            gate_mode=gate_mode,
            gate_bias_init=gate_bias_init,
            pass_step_index=True,
            gradient_checkpointing=gradient_checkpointing,
            check_finite=check_finite,
            bptt_steps=bptt_steps,
            train_loop_range=train_loop_range,
        )

    @property
    def core(self) -> nn.Module:
        return self.loop_engine.core

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> LoopedConvNeXt1DFM:
        m_cfg = config.get("model", {})
        n_cfg = config.get("numerics", {})
        return cls(
            in_channels=int(m_cfg.get("in_channels", 128)),
            seq_len=int(m_cfg.get("seq_len", 128)),
            d_model=int(m_cfg.get("d_model", 512)),
            ffn_mult=int(m_cfg.get("ffn_mult", 4)),
            core_depth=int(m_cfg.get("core_depth", 4)),
            kernel_size=int(m_cfg.get("kernel_size", 7)),
            default_num_loops=int(m_cfg.get("num_loops", 4)),
            max_loops=int(m_cfg.get("max_loops", 16)),
            num_classes=int(m_cfg.get("num_classes", 50)),
            class_dropout_prob=float(m_cfg.get("class_dropout_prob", 0.15)),
            dropout=float(m_cfg.get("dropout", 0.05)),
            injection_mode=m_cfg.get("injection_mode", "add"),
            gate_mode=m_cfg.get("gate_mode", "residual"),
            gate_bias_init=float(m_cfg.get("gate_bias_init", 0.0)),
            gradient_checkpointing=bool(m_cfg.get("gradient_checkpointing", False)),
            check_finite=bool(n_cfg.get("check_finite_activations", False)),
            bptt_steps=m_cfg.get("bptt_steps", None),
            train_loop_range=(
                tuple(m_cfg["train_loop_range"])
                if m_cfg.get("train_loop_range") is not None
                else None
            ),
            clamp_range=m_cfg.get("clamp_range", 6.0),
        )

    def _decode_coda(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.out_proj(self.out_norm(tokens)).transpose(1, 2).contiguous()

    def forward(
        self,
        z_t: torch.Tensor,
        t: torch.Tensor,
        labels: torch.Tensor,
        *,
        num_loops: int | None = None,
        halt_threshold: float | None = None,
        min_loops: int = 1,
        return_all_outputs: bool = True,
        force_drop_mask: torch.Tensor | None = None,
    ) -> LoopedConvNeXt1DFMOutput:
        if z_t.ndim != 3:
            raise ValueError(f"Expected 3D latent [B, C, L], got {tuple(z_t.shape)}.")
        b, _, length = z_t.shape
        if length > self.seq_len:
            raise ValueError(f"Input length {length} exceeds configured seq_len={self.seq_len}.")

        cond = self.time_embed(t) + self.label_embed(labels, force_drop_mask=force_drop_mask)
        h0 = self.in_proj(z_t.transpose(1, 2)) + self.pos_embed[:, :length, :].to(
            device=z_t.device, dtype=z_t.dtype
        )
        looped = self.loop_engine(
            h0,
            num_loops=num_loops,
            halt_threshold=halt_threshold,
            min_loops=min_loops,
            return_all_outputs=False,
            return_hidden_states=return_all_outputs,
            core_kwargs={"cond": cond, "grid_shape": None, "causal": False},
        )
        states = looped.hidden_states if return_all_outputs else [looped.final_output]
        loop_vels = [self._decode_coda(h) for h in states]
        return LoopedConvNeXt1DFMOutput(
            final_velocity=loop_vels[-1],
            loop_velocities=loop_vels,
            steps_executed=looped.steps_executed,
        )

    @torch.no_grad()
    def sample(
        self,
        labels: torch.Tensor,
        *,
        num_steps: int = 24,
        num_loops: int | None = None,
        cfg_scale: float = 2.5,
        sampler: str = "heun",
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b = labels.shape[0]
        device = labels.device
        x = (
            torch.randn((b, self.in_channels, self.seq_len), device=device)
            if noise is None
            else noise.clone().to(device)
        )
        dt = 1.0 / float(num_steps)
        null_labels = torch.full_like(labels, fill_value=self.label_embed.null_class_id)
        use_cfg = cfg_scale > 1.0

        def _guided_v(state: torch.Tensor, t_val: float) -> torch.Tensor:
            t_tensor = torch.full((b,), fill_value=t_val, device=device, dtype=torch.float32)
            v_cond = self.forward(
                state, t_tensor, labels, num_loops=num_loops, return_all_outputs=False
            ).final_velocity
            if use_cfg:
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
    def sample_adaptive(
        self,
        labels: torch.Tensor,
        *,
        num_steps: int = 32,
        max_loops: int = 4,
        min_loops: int = 1,
        halt_threshold: float = 0.05,
        cfg_scale: float = 3.0,
        sampler: str = "heun",
        priors: torch.Tensor | None = None,
        noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Sample with dynamic convergence-based early-exit halting across ODE steps."""
        if num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {num_steps}.")

        b = labels.shape[0]
        device = labels.device
        x = (
            torch.randn((b, self.in_channels, self.image_size, self.image_size), device=device)
            if noise is None
            else noise.clone().to(device)
        )
        dt = 1.0 / float(num_steps)
        null_labels = torch.full_like(labels, fill_value=self.label_embed.null_class_id)
        use_cfg = cfg_scale > 1.0
        total_passes = 0
        total_calls = 0
        loop_profile: list[float] = []

        def _guided_v(state: torch.Tensor, t_val: float) -> tuple[torch.Tensor, float]:
            nonlocal total_passes, total_calls
            t_tensor = torch.full((b,), fill_value=t_val, device=device, dtype=torch.float32)
            out_c = self.forward(
                state,
                t_tensor,
                labels,
                priors=priors,
                num_loops=max_loops,
                halt_threshold=halt_threshold,
                min_loops=min_loops,
                return_all_outputs=False,
            )
            passes = out_c.steps_executed
            calls = 1
            if use_cfg:
                out_u = self.forward(
                    state,
                    t_tensor,
                    null_labels,
                    priors=priors,
                    num_loops=max_loops,
                    halt_threshold=halt_threshold,
                    min_loops=min_loops,
                    return_all_outputs=False,
                )
                vel = out_u.final_velocity + cfg_scale * (out_c.final_velocity - out_u.final_velocity)
                passes += out_u.steps_executed
                calls += 1
            else:
                vel = out_c.final_velocity
            total_passes += passes
            total_calls += calls
            return vel, float(passes) / float(calls)

        for step_idx in range(num_steps):
            t_val = float(step_idx) / float(num_steps)
            v1, p1 = _guided_v(x, t_val)
            if sampler == "heun" and step_idx < num_steps - 1:
                x_pred = x + dt * v1
                v2, p2 = _guided_v(x_pred, min(1.0, t_val + dt))
                x = x + 0.5 * dt * (v1 + v2)
                loop_profile.append(0.5 * (p1 + p2))
            else:
                x = x + dt * v1
                loop_profile.append(p1)

        if self.clamp_range is not None:
            x = x.clamp(-self.clamp_range, self.clamp_range)
        mean_loops = float(total_passes) / float(max(total_calls, 1))
        savings_pct = (1.0 - mean_loops / float(max(max_loops, 1))) * 100.0
        stats: dict[str, Any] = {
            "mean_loops": mean_loops,
            "total_core_passes": total_passes,
            "total_nfe_calls": total_calls,
            "max_loops": max_loops,
            "halt_threshold": halt_threshold,
            "savings_pct": savings_pct,
            "loop_profile": loop_profile,
        }
        return x, stats

    @torch.no_grad()
    def sample_with_loop_progression(
        self,
        labels: torch.Tensor,
        *,
        num_steps: int = 24,
        num_loops: int | None = None,
        cfg_scale: float = 2.5,
        sampler: str = "heun",
        inspect_step: int | None = None,
        noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        b = labels.shape[0]
        device = labels.device
        x = (
            torch.randn((b, self.in_channels, self.seq_len), device=device)
            if noise is None
            else noise.clone().to(device)
        )
        dt = 1.0 / float(num_steps)
        null_labels = torch.full_like(labels, fill_value=self.label_embed.null_class_id)
        use_cfg = cfg_scale > 1.0
        target_step = (
            (num_steps // 2)
            if inspect_step is None
            else max(0, min(num_steps - 1, inspect_step))
        )
        loop_z1_estimates: list[torch.Tensor] = []

        for step_idx in range(num_steps):
            t_val = float(step_idx) / float(num_steps)
            t_tensor = torch.full((b,), fill_value=t_val, device=device, dtype=torch.float32)
            capture = step_idx == target_step
            cond_out = self.forward(
                x, t_tensor, labels, num_loops=num_loops, return_all_outputs=capture
            )
            if use_cfg:
                uncond_out = self.forward(
                    x, t_tensor, null_labels, num_loops=num_loops, return_all_outputs=capture
                )
                v1 = uncond_out.final_velocity + cfg_scale * (
                    cond_out.final_velocity - uncond_out.final_velocity
                )
                if capture:
                    for v_u, v_c in zip(uncond_out.loop_velocities, cond_out.loop_velocities):
                        v_k = v_u + cfg_scale * (v_c - v_u)
                        z1_est = x + (1.0 - t_val) * v_k
                        if self.clamp_range is not None:
                            z1_est = z1_est.clamp(-self.clamp_range, self.clamp_range)
                        loop_z1_estimates.append(z1_est.detach().cpu())
            else:
                v1 = cond_out.final_velocity
                if capture:
                    for v_k in cond_out.loop_velocities:
                        z1_est = x + (1.0 - t_val) * v_k
                        if self.clamp_range is not None:
                            z1_est = z1_est.clamp(-self.clamp_range, self.clamp_range)
                        loop_z1_estimates.append(z1_est.detach().cpu())

            if sampler == "heun" and step_idx < num_steps - 1:
                x_pred = x + dt * v1
                t_next = torch.full(
                    (b,), fill_value=min(1.0, t_val + dt), device=device, dtype=torch.float32
                )
                v2_c = self.forward(
                    x_pred, t_next, labels, num_loops=num_loops, return_all_outputs=False
                ).final_velocity
                if use_cfg:
                    v2_u = self.forward(
                        x_pred, t_next, null_labels, num_loops=num_loops, return_all_outputs=False
                    ).final_velocity
                    v2 = v2_u + cfg_scale * (v2_c - v2_u)
                else:
                    v2 = v2_c
                x = x + 0.5 * dt * (v1 + v2)
            else:
                x = x + dt * v1

        if self.clamp_range is not None:
            return x.clamp(-self.clamp_range, self.clamp_range), loop_z1_estimates
        return x, loop_z1_estimates
