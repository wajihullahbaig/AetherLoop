"""Phase 4: Audio Generation — Looped Flow-Matching Spectrogram DiT (AudioLoop-DiT).

Directly reuses the Phase 3 ``ImageLoopDiT`` engine (built on ``src.core.LoopedBlock``)
for iterative log-Mel spectrogram generation, anchored at every denoising step by
frozen classical Harmonic-Percussive Source Separation (``HPSSPrior``) envelopes.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from src.core.looped_block import GateMode, InjectionMode
from src.models.image_loop_dit import ImageLoopDiT
from src.priors import HPSSPrior


@dataclass
class AudioLoopDiTOutput:
    """Outputs from a single Flow-Matching denoising step of ``AudioLoopDiT``."""

    final_velocity: torch.Tensor          # [B, 1, F, T_frames]
    loop_velocities: list[torch.Tensor]   # [v_1, ..., v_T]


class AudioLoopDiT(nn.Module):
    """Looped Flow-Matching DiT on log-Mel spectrograms with frozen HPSS anchoring.

    Input:
        mel_t:  ``[B, 1, F, T_frames]`` noisy log-Mel spectrogram in ``[-1, 1]``
        t:      ``[B]`` continuous flow-matching time in ``[0, 1]``
        labels: ``[B]`` int64 sound-class labels
    Output:
        ``AudioLoopDiTOutput`` with ``final_velocity`` and ``loop_velocities``
    """

    def __init__(
        self,
        mel_bins: int = 64,
        time_frames: int = 64,
        patch_size: int = 4,
        d_model: int = 256,
        n_heads: int = 4,
        ffn_mult: int = 4,
        core_depth: int = 2,
        default_num_loops: int = 4,
        num_classes: int = 8,
        class_dropout_prob: float = 0.1,
        dropout: float = 0.0,
        use_hpss_anchor: bool = True,
        hpss_kernel: int = 11,
        use_spatial_refine: bool = False,
        refine_channels: int = 64,
        injection_mode: InjectionMode = "add",
        gate_mode: GateMode = "residual",
        gate_bias_init: float = 0.0,
        gradient_checkpointing: bool = False,
        check_finite: bool = False,
    ) -> None:
        super().__init__()
        if mel_bins != time_frames:
            raise ValueError(
                f"AudioLoopDiT currently expects square [F, T] Mel canvas (mel_bins == time_frames), "
                f"got ({mel_bins}, {time_frames})."
            )
        self.mel_bins = int(mel_bins)
        self.time_frames = int(time_frames)
        self.num_classes = int(num_classes)
        self.default_num_loops = int(default_num_loops)
        self.use_hpss_anchor = bool(use_hpss_anchor)

        self.hpss: HPSSPrior | None = (
            HPSSPrior(harmonic_kernel=hpss_kernel, percussive_kernel=hpss_kernel)
            if self.use_hpss_anchor
            else None
        )

        # Directly reuse the Phase 3 looped Flow-Matching DiT engine
        self.dit = ImageLoopDiT(
            in_channels=1,
            image_size=mel_bins,
            patch_size=patch_size,
            d_model=d_model,
            n_heads=n_heads,
            ffn_mult=ffn_mult,
            core_depth=core_depth,
            default_num_loops=default_num_loops,
            num_classes=num_classes,
            class_dropout_prob=class_dropout_prob,
            dropout=dropout,
            prior_channels=2 if self.use_hpss_anchor else 0,
            use_spatial_refine=use_spatial_refine,
            refine_channels=refine_channels,
            injection_mode=injection_mode,
            gate_mode=gate_mode,
            gate_bias_init=gate_bias_init,
            gradient_checkpointing=gradient_checkpointing,
            check_finite=check_finite,
        )

    @property
    def core(self) -> nn.Module:
        """Expose the weight-tied recurrent DiT core for gradient-norm monitoring."""
        return self.dit.core

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> AudioLoopDiT:
        """Instantiate ``AudioLoopDiT`` from a resolved Phase 4 YAML config."""
        m_cfg = config.get("model", {})
        p_cfg = config.get("priors", {})
        n_cfg = config.get("numerics", {})
        return cls(
            mel_bins=int(m_cfg.get("mel_bins", 64)),
            time_frames=int(m_cfg.get("time_frames", 64)),
            patch_size=int(m_cfg.get("patch_size", 4)),
            d_model=int(m_cfg.get("d_model", 256)),
            n_heads=int(m_cfg.get("n_heads", 4)),
            ffn_mult=int(m_cfg.get("ffn_mult", 4)),
            core_depth=int(m_cfg.get("core_depth", 2)),
            default_num_loops=int(m_cfg.get("num_loops", 4)),
            num_classes=int(m_cfg.get("num_classes", 8)),
            class_dropout_prob=float(m_cfg.get("class_dropout_prob", 0.1)),
            dropout=float(m_cfg.get("dropout", 0.0)),
            use_hpss_anchor=bool(m_cfg.get("use_hpss_anchor", p_cfg.get("use_hpss", True))),
            hpss_kernel=int(p_cfg.get("hpss_kernel", 11)),
            use_spatial_refine=bool(m_cfg.get("use_spatial_refine", False)),
            refine_channels=int(m_cfg.get("refine_channels", 64)),
            injection_mode=m_cfg.get("injection_mode", "add"),
            gate_mode=m_cfg.get("gate_mode", "residual"),
            gate_bias_init=float(m_cfg.get("gate_bias_init", 0.0)),
            gradient_checkpointing=bool(m_cfg.get("gradient_checkpointing", False)),
            check_finite=bool(n_cfg.get("check_finite_activations", False)),
        )

    def _compute_hpss(self, mel_t: torch.Tensor) -> torch.Tensor | None:
        if self.hpss is None:
            return None
        with torch.no_grad():
            return self.hpss(mel_t)

    def forward(
        self,
        mel_t: torch.Tensor,
        t: torch.Tensor,
        labels: torch.Tensor,
        *,
        num_loops: int | None = None,
        return_all_outputs: bool = True,
        force_drop_mask: torch.Tensor | None = None,
    ) -> AudioLoopDiTOutput:
        """Predict spectrogram Flow-Matching velocity across ``T`` weight-tied loops."""
        hpss_anchor = self._compute_hpss(mel_t)
        out = self.dit(
            mel_t,
            t,
            labels,
            priors=hpss_anchor,
            num_loops=num_loops,
            return_all_outputs=return_all_outputs,
            force_drop_mask=force_drop_mask,
        )
        return AudioLoopDiTOutput(
            final_velocity=out.final_velocity,
            loop_velocities=out.loop_velocities,
        )

    @torch.no_grad()
    def sample(
        self,
        labels: torch.Tensor,
        *,
        num_steps: int = 20,
        num_loops: int | None = None,
        cfg_scale: float = 2.0,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Generate log-Mel spectrograms ``[B, 1, F, T]`` in ``[-1, 1]`` via Euler ODE integration."""
        if num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {num_steps}.")

        b = labels.shape[0]
        device = labels.device
        x = (
            torch.randn((b, 1, self.mel_bins, self.time_frames), device=device)
            if noise is None
            else noise.clone().to(device)
        )
        dt = 1.0 / float(num_steps)
        null_labels = torch.full_like(labels, fill_value=self.dit.label_embed.null_class_id)
        use_cfg = cfg_scale > 1.0

        for step_idx in range(num_steps):
            t_val = float(step_idx) / float(num_steps)
            t_tensor = torch.full((b,), fill_value=t_val, device=device, dtype=torch.float32)

            v_cond = self.forward(
                x, t_tensor, labels, num_loops=num_loops, return_all_outputs=False
            ).final_velocity
            if use_cfg:
                v_uncond = self.forward(
                    x, t_tensor, null_labels, num_loops=num_loops, return_all_outputs=False
                ).final_velocity
                v = v_uncond + cfg_scale * (v_cond - v_uncond)
            else:
                v = v_cond

            x = x + dt * v

        return x.clamp(-1.0, 1.0)

    @torch.no_grad()
    def sample_with_loop_progression(
        self,
        labels: torch.Tensor,
        *,
        num_steps: int = 20,
        num_loops: int | None = None,
        cfg_scale: float = 2.0,
        inspect_step: int | None = None,
        noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Sample spectrograms and capture per-loop clean estimates ``S_hat_1^(k)`` at ``inspect_step``."""
        b = labels.shape[0]
        device = labels.device
        x = (
            torch.randn((b, 1, self.mel_bins, self.time_frames), device=device)
            if noise is None
            else noise.clone().to(device)
        )
        dt = 1.0 / float(num_steps)
        null_labels = torch.full_like(labels, fill_value=self.dit.label_embed.null_class_id)
        use_cfg = cfg_scale > 1.0
        target_step = (num_steps // 2) if inspect_step is None else max(0, min(num_steps - 1, inspect_step))
        loop_estimates: list[torch.Tensor] = []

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
                v = uncond_out.final_velocity + cfg_scale * (
                    cond_out.final_velocity - uncond_out.final_velocity
                )
                if capture:
                    for v_u, v_c in zip(uncond_out.loop_velocities, cond_out.loop_velocities):
                        v_k = v_u + cfg_scale * (v_c - v_u)
                        loop_estimates.append((x + (1.0 - t_val) * v_k).clamp(-1.0, 1.0).detach().cpu())
            else:
                v = cond_out.final_velocity
                if capture:
                    for v_k in cond_out.loop_velocities:
                        loop_estimates.append((x + (1.0 - t_val) * v_k).clamp(-1.0, 1.0).detach().cpu())

            x = x + dt * v

        return x.clamp(-1.0, 1.0), loop_estimates
