"""Phase 3: Color Image Generation — Looped Flow-Matching Diffusion Transformer (ImageLoop-DiT).

Adapts the shared weight-tied ``src.core.LoopedBlock`` engine to Rectified Flow /
Flow-Matching on full-color RGB images (e.g. CIFAR-10 32x32, Oxford-102 Flowers 64x64),
running ``T`` weight-tied AdaLN-DiT passes inside each denoising step with Deep
Supervision across all internal loop depths ``k = 1..T``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from src.core import LoopedBlock
from src.core.looped_block import GateMode, InjectionMode


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Apply AdaLN shift & scale modulation ``x * (1 + scale) + shift``."""
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


def compute_flow_matching_targets(
    x_clean: torch.Tensor,
    noise: torch.Tensor | None = None,
    t: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct Rectified Flow linear-interpolant state ``x_t`` and target velocity ``v*``.

    ``x_t = (1 - t) * x_0 + t * x_1`` with exact velocity ``v* = x_1 - x_0``.

    Input:
        x_clean: ``[B, C, H, W]`` clean target images in ``[-1, 1]``
    Output:
        x_t:      ``[B, C, H, W]`` interpolated noisy state
        t:        ``[B]`` continuous time in ``[0, 1]``
        v_target: ``[B, C, H, W]`` exact velocity target ``x_clean - noise``
    """
    b = x_clean.shape[0]
    device = x_clean.device
    dtype = x_clean.dtype

    x_0 = torch.randn_like(x_clean) if noise is None else noise
    if t is None:
        t = torch.rand(b, device=device, dtype=torch.float32)
    t_view = t.to(dtype=dtype).view(b, 1, 1, 1)
    x_t = (1.0 - t_view) * x_0 + t_view * x_clean
    v_target = x_clean - x_0
    return x_t, t, v_target


def _build_2d_sincos_pos_embed(grid_h: int, grid_w: int, d_model: int) -> torch.Tensor:
    """Create fixed 2D sinusoidal positional embeddings ``[1, grid_h * grid_w, d_model]``."""
    if d_model % 4 != 0:
        raise ValueError(f"d_model must be divisible by 4 for 2D sincos pos embed, got {d_model}.")
    half_d = d_model // 2
    quarter_d = d_model // 4
    omega = torch.arange(quarter_d, dtype=torch.float32) / float(quarter_d)
    omega = 1.0 / (10000.0**omega)

    ys = torch.arange(grid_h, dtype=torch.float32)
    xs = torch.arange(grid_w, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")

    out_y = torch.einsum("n,d->nd", grid_y.reshape(-1), omega)
    out_x = torch.einsum("n,d->nd", grid_x.reshape(-1), omega)
    emb_y = torch.cat([torch.sin(out_y), torch.cos(out_y)], dim=-1)  # [N, half_d]
    emb_x = torch.cat([torch.sin(out_x), torch.cos(out_x)], dim=-1)  # [N, half_d]
    assert emb_y.shape[1] == half_d and emb_x.shape[1] == half_d
    return torch.cat([emb_y, emb_x], dim=-1).unsqueeze(0)  # [1, N, D]


class TimestepEmbedder(nn.Module):
    """Sinusoidal continuous-time ``t in [0, 1]`` embedder -> ``[B, d_model]``."""

    def __init__(self, d_model: int, freq_dim: int = 128) -> None:
        super().__init__()
        self.freq_dim = int(freq_dim)
        self.mlp = nn.Sequential(
            nn.Linear(self.freq_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=t.device, dtype=torch.float32)
            / max(half, 1)
        )
        args = (t.float() * 1000.0).unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(emb.to(dtype=self.mlp[0].weight.dtype))


class LabelEmbedder(nn.Module):
    """Class label embedder with an extra null-class slot for Classifier-Free Guidance."""

    def __init__(self, num_classes: int, d_model: int, dropout_prob: float = 0.1) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.null_class_id = self.num_classes
        self.dropout_prob = float(dropout_prob)
        self.embedding = nn.Embedding(self.num_classes + 1, d_model)

    def forward(
        self,
        labels: torch.Tensor,
        *,
        force_drop_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if force_drop_mask is not None:
            dropped = torch.where(force_drop_mask, self.null_class_id, labels)
        elif self.training and self.dropout_prob > 0.0:
            drop_mask = torch.rand(labels.shape, device=labels.device) < self.dropout_prob
            dropped = torch.where(drop_mask, self.null_class_id, labels)
        else:
            dropped = labels
        return self.embedding(dropped)


class PatchEmbedPrelude(nn.Module):
    """Patchifies ``[B, C, H, W]`` into ``[B, N, D]`` with fixed 2D sincos positional embeddings."""

    def __init__(
        self,
        in_channels: int,
        image_size: int,
        patch_size: int,
        d_model: int,
    ) -> None:
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError(
                f"image_size ({image_size}) must be divisible by patch_size ({patch_size})."
            )
        self.in_channels = int(in_channels)
        self.image_size = int(image_size)
        self.patch_size = int(patch_size)
        self.grid_size = self.image_size // self.patch_size
        self.num_patches = self.grid_size * self.grid_size

        self.proj = nn.Conv2d(
            in_channels, d_model, kernel_size=patch_size, stride=patch_size
        )
        pos = _build_2d_sincos_pos_embed(self.grid_size, self.grid_size, d_model)
        self.register_buffer("pos_embed", pos)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # [B, C, H, W] -> [B, D, H/P, W/P] -> [B, N, D]
        tokens = self.proj(x).flatten(2).transpose(1, 2)
        return tokens + self.pos_embed.to(device=tokens.device, dtype=tokens.dtype)


class AdaLNDiTBlock(nn.Module):
    """Single DiT Transformer block with AdaLN-Zero timestep/class modulation."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ffn_mult: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        hidden = d_model * ffn_mult
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(approximate="tanh"),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
            nn.Dropout(dropout),
        )
        self.adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 6 * d_model),
        )
        # Small init keeps AdaLN modulation stable across deep recurrent loops.
        nn.init.zeros_(self.adaLN[1].weight)
        nn.init.zeros_(self.adaLN[1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN(
            cond
        ).chunk(6, dim=-1)

        h1 = _modulate(self.norm1(x), shift_msa, scale_msa)
        attn_out, _ = self.attn(h1, h1, h1, need_weights=False)
        x = x + gate_msa.unsqueeze(1) * attn_out

        h2 = _modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(h2)
        return x


class LoopedDiTCore(nn.Module):
    """Weight-tied stack of ``core_depth`` AdaLN-DiT blocks invoked ``T`` times by ``LoopedBlock``."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ffn_mult: int = 4,
        core_depth: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                AdaLNDiTBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    ffn_mult=ffn_mult,
                    dropout=dropout,
                )
                for _ in range(core_depth)
            ]
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = x
        for block in self.blocks:
            h = block(h, cond=cond)
        return h - x  # Return proposed delta for LoopedBlock's GatedResidualUpdate


class UnpatchifyCoda(nn.Module):
    """Maps latent patch tokens ``[B, N, D]`` back to RGB velocity field ``[B, C, H, W]``."""

    def __init__(
        self,
        d_model: int,
        out_channels: int,
        patch_size: int,
        grid_size: int,
    ) -> None:
        super().__init__()
        self.out_channels = int(out_channels)
        self.patch_size = int(patch_size)
        self.grid_size = int(grid_size)
        self.norm = nn.LayerNorm(d_model, eps=1e-6)
        self.proj = nn.Linear(d_model, self.patch_size * self.patch_size * self.out_channels)
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.proj.bias)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        b, n, _ = tokens.shape
        p = self.patch_size
        g = self.grid_size
        c = self.out_channels
        if n != g * g:
            raise ValueError(f"Expected {g * g} tokens for {g}x{g} grid, got {n}.")
        patches = self.proj(self.norm(tokens))  # [B, g*g, p*p*c]
        patches = patches.view(b, g, g, p, p, c)
        img = patches.permute(0, 5, 1, 3, 2, 4).contiguous()  # [B, C, g, p, g, p]
        return img.view(b, c, g * p, g * p)


class SmoothUnpatchifyCoda(nn.Module):
    """Unpatchifies tokens and applies a residual 3x3 Conv2d refinement to remove patch seams.

    Input:  ``[B, N, D]`` patch tokens
    Output: ``[B, C, H, W]`` spatially smooth RGB image or spectrogram velocity field
    """

    def __init__(
        self,
        d_model: int,
        out_channels: int,
        patch_size: int,
        grid_size: int,
        refine_channels: int = 64,
    ) -> None:
        super().__init__()
        self.base = UnpatchifyCoda(
            d_model=d_model,
            out_channels=out_channels,
            patch_size=patch_size,
            grid_size=grid_size,
        )
        groups = min(8, refine_channels)
        while refine_channels % groups != 0 and groups > 1:
            groups -= 1
        self.refine = nn.Sequential(
            nn.Conv2d(out_channels, refine_channels, kernel_size=3, padding=1),
            nn.GroupNorm(groups, refine_channels),
            nn.SiLU(),
            nn.Conv2d(refine_channels, refine_channels, kernel_size=3, padding=1),
            nn.GroupNorm(groups, refine_channels),
            nn.SiLU(),
            nn.Conv2d(refine_channels, out_channels, kernel_size=3, padding=1),
        )
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        base_map = self.base(tokens)
        return base_map + self.refine(base_map)


@dataclass
class ImageLoopDiTOutput:
    """Outputs from a single denoising step of ``ImageLoopDiT``."""

    final_velocity: torch.Tensor          # [B, C, H, W]
    loop_velocities: list[torch.Tensor]   # [v_1, ..., v_T]


class ImageLoopDiT(nn.Module):
    """Looped Flow-Matching Diffusion Transformer for full-color RGB generation.

    Reuses ``src.core.LoopedBlock`` to execute ``T`` weight-tied AdaLN-DiT passes
    inside every denoising step, with Deep Supervision across all internal depths.

    Input:
        x_t:    ``[B, C, H, W]`` noisy RGB image at time ``t in [0, 1]``
        t:      ``[B]`` continuous flow-matching time in ``[0, 1]``
        labels: ``[B]`` int64 class labels (0..num_classes-1, or num_classes for null)
    Output:
        ``ImageLoopDiTOutput`` with ``final_velocity`` and ``loop_velocities`` ``[B, C, H, W]``
    """

    def __init__(
        self,
        in_channels: int = 3,
        image_size: int = 32,
        patch_size: int = 4,
        d_model: int = 256,
        n_heads: int = 4,
        ffn_mult: int = 4,
        core_depth: int = 2,
        default_num_loops: int = 4,
        num_classes: int = 10,
        class_dropout_prob: float = 0.1,
        dropout: float = 0.0,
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
        clamp_range: float | None = 1.0,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.image_size = int(image_size)
        self.patch_size = int(patch_size)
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

        prelude = PatchEmbedPrelude(
            in_channels=in_channels,
            image_size=image_size,
            patch_size=patch_size,
            d_model=d_model,
        )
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

        core = LoopedDiTCore(
            d_model=d_model,
            n_heads=n_heads,
            ffn_mult=ffn_mult,
            core_depth=core_depth,
            dropout=dropout,
        )
        if use_spatial_refine:
            coda: nn.Module = SmoothUnpatchifyCoda(
                d_model=d_model,
                out_channels=in_channels,
                patch_size=patch_size,
                grid_size=prelude.grid_size,
                refine_channels=refine_channels,
            )
        else:
            coda = UnpatchifyCoda(
                d_model=d_model,
                out_channels=in_channels,
                patch_size=patch_size,
                grid_size=prelude.grid_size,
            )

        self.loop_engine = LoopedBlock(
            prelude=prelude,
            core=core,
            coda=coda,
            hidden_dim=d_model,
            default_num_loops=default_num_loops,
            channel_dim=-1,
            anchor_dim=d_model,
            injection_mode=injection_mode,
            inject_prelude=True,
            gate_mode=gate_mode,
            gate_bias_init=gate_bias_init,
            gradient_checkpointing=gradient_checkpointing,
            check_finite=check_finite,
            bptt_steps=bptt_steps,
            train_loop_range=train_loop_range,
        )

    @property
    def core(self) -> nn.Module:
        """Expose the weight-tied recurrent DiT core for gradient-norm monitoring."""
        return self.loop_engine.core

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        prior_channels: int = 0,
    ) -> ImageLoopDiT:
        """Instantiate ``ImageLoopDiT`` from a resolved Phase 3 YAML config."""
        m_cfg = config.get("model", {})
        n_cfg = config.get("numerics", {})
        return cls(
            in_channels=int(m_cfg.get("in_channels", 3)),
            image_size=int(m_cfg.get("image_size", 32)),
            patch_size=int(m_cfg.get("patch_size", 4)),
            d_model=int(m_cfg.get("d_model", 256)),
            n_heads=int(m_cfg.get("n_heads", 4)),
            ffn_mult=int(m_cfg.get("ffn_mult", 4)),
            core_depth=int(m_cfg.get("core_depth", 2)),
            default_num_loops=int(m_cfg.get("num_loops", 4)),
            num_classes=int(m_cfg.get("num_classes", 10)),
            class_dropout_prob=float(m_cfg.get("class_dropout_prob", 0.1)),
            dropout=float(m_cfg.get("dropout", 0.0)),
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
            clamp_range=m_cfg.get("clamp_range", 1.0),
        )

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        labels: torch.Tensor,
        *,
        priors: torch.Tensor | None = None,
        num_loops: int | None = None,
        return_all_outputs: bool = True,
        force_drop_mask: torch.Tensor | None = None,
    ) -> ImageLoopDiTOutput:
        """Predict Flow-Matching velocity across ``T`` weight-tied DiT loop depths."""
        cond = self.time_embed(t) + self.label_embed(labels, force_drop_mask=force_drop_mask)
        anchor: torch.Tensor | None = None
        if priors is not None:
            if self.prior_embed is None:
                raise ValueError(
                    "Received 'priors' tensor but model was initialized with prior_channels=0."
                )
            anchor = self.prior_embed(priors)

        looped = self.loop_engine(
            x_t,
            num_loops=num_loops,
            anchor=anchor,
            return_all_outputs=return_all_outputs,
            core_kwargs={"cond": cond},
        )
        return ImageLoopDiTOutput(
            final_velocity=looped.final_output,
            loop_velocities=looped.loop_outputs,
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
        """Generate full-color RGB images in ``[-1, 1]`` via Euler or 2nd-order Heun ODE."""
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
    def sample_with_loop_progression(
        self,
        labels: torch.Tensor,
        *,
        num_steps: int = 20,
        num_loops: int | None = None,
        cfg_scale: float = 2.0,
        sampler: str = "euler",
        inspect_step: int | None = None,
        noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Sample RGB images and capture per-loop clean estimates ``x_hat_1^(k)`` at ``inspect_step``.

        Returns:
            ``(final_images, loop_x1_estimates)`` where ``loop_x1_estimates`` has length ``T``
            and each entry is ``[B, C, H, W]`` in ``[-1, 1]``, showing how internal loops
            ``k = 1..T`` refine structure, color, and texture within a single denoising step.
        """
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
        target_step = (num_steps // 2) if inspect_step is None else max(0, min(num_steps - 1, inspect_step))
        loop_x1_estimates: list[torch.Tensor] = []

        for step_idx in range(num_steps):
            t_val = float(step_idx) / float(num_steps)
            t_tensor = torch.full((b,), fill_value=t_val, device=device, dtype=torch.float32)
            capture = step_idx == target_step

            cond_out = self.forward(
                x,
                t_tensor,
                labels,
                num_loops=num_loops,
                return_all_outputs=capture,
            )
            if use_cfg:
                uncond_out = self.forward(
                    x,
                    t_tensor,
                    null_labels,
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
            return x.clamp(-self.clamp_range, self.clamp_range), loop_x1_estimates
        return x, loop_x1_estimates
