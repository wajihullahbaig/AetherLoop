"""Phase 6: Single Unified Multi-Modal AetherLoop Architecture.

Uses **one single weight-tied ``LoopedBlock``** (shared ``UnifiedLoopedCore``,
shared ``InputInjector``, and shared ``GatedResidualUpdate``) across four
distinct modalities and tasks on a single GPU:

  1. ``image_cls`` — Image Classification (e.g. CIFAR-10 / Fashion-MNIST)
  2. ``image_gen`` — Color Image Generation via Flow-Matching (e.g. CIFAR-10)
  3. ``audio_gen`` — Audio Mel-Spectrogram Generation via Flow-Matching + HPSS
  4. ``text_gen``  — Causal Character-Level Text Generation (e.g. TinyShakespeare)

Lightweight modality-specific Preludes (patchifiers/tokenizers) and Codas
(classification, unpatchify, vocabulary heads) plug into the exact same
recurrent engine, with Deep Supervision across all loop depths ``t = 1..T``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn as nn

from src.core import LoopedBlock, MultiModalConvNeXtCore
from src.core.looped_block import GateMode, InjectionMode
from src.models.image_loop_dit import (
    LabelEmbedder,
    PatchEmbedPrelude,
    SmoothUnpatchifyCoda,
    TimestepEmbedder,
    UnpatchifyCoda,
)
from src.priors import HPSSPrior, VisionPriorExtractor

TaskName = Literal["image_cls", "image_gen", "audio_gen", "text_gen"]
TASK_TO_ID: dict[str, int] = {
    "image_cls": 0,
    "image_gen": 1,
    "audio_gen": 2,
    "text_gen": 3,
}


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class UnifiedAdaLNBlock(nn.Module):
    """AdaLN-modulated Transformer block supporting both bidirectional and causal attention.

    Input:
        x:         ``[B, N, D]``
        cond:      ``[B, D]`` conditioning vector (task + optional time/class)
        attn_mask: optional ``[N, N]`` additive mask (e.g. causal upper-triangular ``-inf``)
    Output:
        h:         ``[B, N, D]``
    """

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
        nn.init.zeros_(self.adaLN[1].weight)
        nn.init.zeros_(self.adaLN[1].bias)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN(
            cond
        ).chunk(6, dim=-1)

        h1 = _modulate(self.norm1(x), shift_msa, scale_msa)
        attn_out, _ = self.attn(
            h1, h1, h1, attn_mask=attn_mask, need_weights=False
        )
        x = x + gate_msa.unsqueeze(1) * attn_out

        h2 = _modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(h2)
        return x


class UnifiedLoopedCore(nn.Module):
    """Shared weight-tied Transformer stack reused across all 4 AetherLoop modalities.

    Note: Reuse of a single core keeps total parameter count compact for single-GPU
    training while trading ``O(T)`` compute/activation memory for effective depth.
    """

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 4,
        ffn_mult: int = 4,
        core_depth: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                UnifiedAdaLNBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    ffn_mult=ffn_mult,
                    dropout=dropout,
                )
                for _ in range(core_depth)
            ]
        )

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        causal: bool = False,
        grid_shape: tuple[int, int] | None = None,
        step_idx: int | None = None,
    ) -> torch.Tensor:
        del grid_shape, step_idx  # Accepted for signature parity with MultiModalConvNeXtCore
        attn_mask: torch.Tensor | None = None
        if causal:
            seq_len = x.shape[1]
            attn_mask = torch.triu(
                torch.full((seq_len, seq_len), float("-inf"), device=x.device, dtype=x.dtype),
                diagonal=1,
            )
        h = x
        for block in self.blocks:
            h = block(h, cond=cond, attn_mask=attn_mask)
        return h - x  # Candidate residual delta for GatedResidualUpdate


@dataclass
class UnifiedTaskOutput:
    """Structured per-loop output returned by every ``UnifiedAetherLoop`` task forward."""

    task: TaskName
    final_output: torch.Tensor
    loop_outputs: list[torch.Tensor]


class UnifiedAetherLoop(nn.Module):
    """Single Unified Recurrent-Depth Architecture for Vision, Image Gen, Audio Gen, and Text.

    All four tasks share **one** ``LoopedBlock`` instance (``self.loop_engine``)
    containing the shared ``UnifiedLoopedCore``, ``InputInjector``, and
    ``GatedResidualUpdate``.
    """

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 4,
        ffn_mult: int = 4,
        core_depth: int = 2,
        default_num_loops: int = 4,
        dropout: float = 0.05,
        # Vision / Image Gen
        image_channels: int = 3,
        image_size: int = 32,
        image_patch_size: int = 4,
        image_num_classes: int = 10,
        use_vision_prior: bool = True,
        image_clamp_range: float | None = 1.0,
        # Audio Gen
        mel_size: int = 64,
        audio_patch_size: int = 4,
        audio_num_classes: int = 8,
        use_hpss_anchor: bool = True,
        hpss_kernel: int = 11,
        # Text Gen
        vocab_size: int = 96,
        max_text_len: int = 128,
        # Loop engine options
        core_type: Literal["transformer", "convnext"] = "transformer",
        conv_kernel_size: int = 7,
        pass_step_index: bool | None = None,
        max_loops: int = 16,
        use_spatial_refine: bool = False,
        refine_channels: int = 64,
        class_dropout_prob: float = 0.1,
        injection_mode: InjectionMode = "add",
        gate_mode: GateMode = "residual",
        gate_bias_init: float = 0.0,
        gradient_checkpointing: bool = False,
        check_finite: bool = False,
        bptt_steps: int | None = None,
        train_loop_range: tuple[int, int] | None = None,
    ) -> None:
        super().__init__()
        if core_type not in ("transformer", "convnext"):
            raise ValueError(
                f"Unsupported core_type '{core_type}'. Expected 'transformer' or 'convnext'."
            )
        self.d_model = int(d_model)
        self.core_type: Literal["transformer", "convnext"] = core_type
        self.conv_kernel_size = int(conv_kernel_size)
        self.pass_step_index = (
            (core_type == "convnext") if pass_step_index is None else bool(pass_step_index)
        )
        self.max_loops = int(max_loops)
        self.default_num_loops = int(default_num_loops)
        self.image_channels = int(image_channels)
        self.image_size = int(image_size)
        self.image_num_classes = int(image_num_classes)
        self.image_clamp_range = None if image_clamp_range is None else float(image_clamp_range)
        self.mel_size = int(mel_size)
        self.audio_num_classes = int(audio_num_classes)
        self.vocab_size = int(vocab_size)
        self.max_text_len = int(max_text_len)
        self.use_vision_prior = bool(use_vision_prior)
        self.use_hpss_anchor = bool(use_hpss_anchor)

        # Shared task & timestep conditioning
        self.task_embed = nn.Embedding(len(TASK_TO_ID), d_model)
        self.time_embed = TimestepEmbedder(d_model=d_model)

        # THE single shared weight-tied recurrent engine across all modalities
        shared_core: nn.Module
        if self.core_type == "convnext":
            shared_core = MultiModalConvNeXtCore(
                d_model=d_model,
                cond_dim=d_model,
                ffn_mult=ffn_mult,
                core_depth=core_depth,
                kernel_size=self.conv_kernel_size,
                dropout=dropout,
                max_loops=self.max_loops,
                enable_causal_1d=True,
            )
        else:
            shared_core = UnifiedLoopedCore(
                d_model=d_model,
                n_heads=n_heads,
                ffn_mult=ffn_mult,
                core_depth=core_depth,
                dropout=dropout,
            )
        self.loop_engine = LoopedBlock(
            prelude=nn.Identity(),
            core=shared_core,
            coda=nn.Identity(),
            hidden_dim=d_model,
            default_num_loops=default_num_loops,
            channel_dim=-1,
            anchor_dim=d_model,
            injection_mode=injection_mode,
            inject_prelude=True,
            gate_mode=gate_mode,
            gate_bias_init=gate_bias_init,
            pass_step_index=self.pass_step_index,
            gradient_checkpointing=gradient_checkpointing,
            check_finite=check_finite,
            bptt_steps=bptt_steps,
            train_loop_range=train_loop_range,
        )

        # --- Vision / Image adapters ---
        self.image_patch_size = int(image_patch_size)
        self.audio_patch_size = int(audio_patch_size)
        self.use_spatial_refine = bool(use_spatial_refine)
        self.image_prelude = PatchEmbedPrelude(
            in_channels=image_channels,
            image_size=image_size,
            patch_size=image_patch_size,
            d_model=d_model,
        )
        self.image_label_embed = LabelEmbedder(
            num_classes=image_num_classes,
            d_model=d_model,
            dropout_prob=class_dropout_prob,
        )
        if self.use_spatial_refine:
            self.image_gen_coda: nn.Module = SmoothUnpatchifyCoda(
                d_model=d_model,
                out_channels=image_channels,
                patch_size=image_patch_size,
                grid_size=self.image_prelude.grid_size,
                refine_channels=refine_channels,
            )
        else:
            self.image_gen_coda = UnpatchifyCoda(
                d_model=d_model,
                out_channels=image_channels,
                patch_size=image_patch_size,
                grid_size=self.image_prelude.grid_size,
            )

        # Classical vision prior anchor (frozen Sobel/Laplacian) for image_cls
        self.vision_prior: VisionPriorExtractor | None = None
        self.vision_prior_embed: PatchEmbedPrelude | None = None
        if self.use_vision_prior:
            self.vision_prior = VisionPriorExtractor(
                num_pyramid_levels=2,
                use_sobel=True,
                use_hessian=False,
                pyramid_on_luminance=True,
                input_channels=image_channels,
            )
            self.vision_prior_embed = PatchEmbedPrelude(
                in_channels=self.vision_prior.out_channels,
                image_size=image_size,
                patch_size=image_patch_size,
                d_model=d_model,
            )

        # Classification token & head
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.cls_coda = nn.Sequential(
            nn.LayerNorm(d_model, eps=1e-6),
            nn.Linear(d_model, image_num_classes),
        )

        # --- Audio spectrogram adapters ---
        self.audio_prelude = PatchEmbedPrelude(
            in_channels=1,
            image_size=mel_size,
            patch_size=audio_patch_size,
            d_model=d_model,
        )
        self.audio_label_embed = LabelEmbedder(
            num_classes=audio_num_classes,
            d_model=d_model,
            dropout_prob=class_dropout_prob,
        )
        if self.use_spatial_refine:
            self.audio_gen_coda: nn.Module = SmoothUnpatchifyCoda(
                d_model=d_model,
                out_channels=1,
                patch_size=audio_patch_size,
                grid_size=self.audio_prelude.grid_size,
                refine_channels=refine_channels,
            )
        else:
            self.audio_gen_coda = UnpatchifyCoda(
                d_model=d_model,
                out_channels=1,
                patch_size=audio_patch_size,
                grid_size=self.audio_prelude.grid_size,
            )
        self.hpss_prior: HPSSPrior | None = (
            HPSSPrior(harmonic_kernel=hpss_kernel, percussive_kernel=hpss_kernel)
            if self.use_hpss_anchor
            else None
        )
        self.audio_prior_embed: PatchEmbedPrelude | None = (
            PatchEmbedPrelude(
                in_channels=2,
                image_size=mel_size,
                patch_size=audio_patch_size,
                d_model=d_model,
            )
            if self.use_hpss_anchor
            else None
        )

        # --- Text adapters ---
        self.text_token_embed = nn.Embedding(vocab_size, d_model)
        self.text_pos_embed = nn.Parameter(torch.randn(1, max_text_len, d_model) * 0.02)
        self.text_dropout = nn.Dropout(dropout)
        self.text_coda = nn.Sequential(
            nn.LayerNorm(d_model, eps=1e-6),
            nn.Linear(d_model, vocab_size),
        )

    @property
    def core(self) -> nn.Module:
        """Expose the single shared weight-tied recurrent core for grad-norm logging."""
        return self.loop_engine.core

    def parameter_breakdown(self) -> dict[str, int]:
        """Return parameter counts split between the shared core and modality adapters."""
        shared_params = sum(p.numel() for p in self.loop_engine.parameters())
        total_params = sum(p.numel() for p in self.parameters())
        return {
            "shared_loop_engine_params": shared_params,
            "adapter_params": total_params - shared_params,
            "total_params": total_params,
        }

    def _task_cond(self, batch_size: int, task: TaskName, device: torch.device) -> torch.Tensor:
        tid = torch.full((batch_size,), fill_value=TASK_TO_ID[task], dtype=torch.long, device=device)
        return self.task_embed(tid)

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        vocab_size: int | None = None,
        audio_num_classes: int | None = None,
    ) -> UnifiedAetherLoop:
        """Build ``UnifiedAetherLoop`` from a resolved Phase 6 YAML config."""
        m_cfg = config.get("model", {})
        n_cfg = config.get("numerics", {})
        return cls(
            d_model=int(m_cfg.get("d_model", 256)),
            n_heads=int(m_cfg.get("n_heads", 4)),
            ffn_mult=int(m_cfg.get("ffn_mult", 4)),
            core_depth=int(m_cfg.get("core_depth", 2)),
            default_num_loops=int(m_cfg.get("num_loops", 4)),
            dropout=float(m_cfg.get("dropout", 0.05)),
            image_channels=int(m_cfg.get("image_channels", 3)),
            image_size=int(m_cfg.get("image_size", 32)),
            image_patch_size=int(m_cfg.get("image_patch_size", 4)),
            image_num_classes=int(m_cfg.get("image_num_classes", 10)),
            use_vision_prior=bool(m_cfg.get("use_vision_prior", True)),
            image_clamp_range=m_cfg.get("image_clamp_range", 1.0),
            mel_size=int(m_cfg.get("mel_size", 64)),
            audio_patch_size=int(m_cfg.get("audio_patch_size", 4)),
            audio_num_classes=int(
                audio_num_classes if audio_num_classes is not None else m_cfg.get("audio_num_classes", 8)
            ),
            use_hpss_anchor=bool(m_cfg.get("use_hpss_anchor", True)),
            hpss_kernel=int(m_cfg.get("hpss_kernel", 11)),
            vocab_size=int(vocab_size if vocab_size is not None else m_cfg.get("vocab_size", 96)),
            max_text_len=int(m_cfg.get("max_text_len", 128)),
            use_spatial_refine=bool(m_cfg.get("use_spatial_refine", False)),
            core_type=m_cfg.get("core_type", "transformer"),
            conv_kernel_size=int(m_cfg.get("conv_kernel_size", 7)),
            pass_step_index=m_cfg.get("pass_step_index", None),
            max_loops=int(m_cfg.get("max_loops", 16)),
            refine_channels=int(m_cfg.get("refine_channels", 64)),
            class_dropout_prob=float(m_cfg.get("class_dropout_prob", 0.1)),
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
        )

    def forward_image_cls(
        self,
        images: torch.Tensor,
        *,
        num_loops: int | None = None,
        return_all_outputs: bool = True,
    ) -> UnifiedTaskOutput:
        """Classify RGB images ``[B, C, H, W] -> logits [B, num_classes]``."""
        b = images.shape[0]
        tokens = self.image_prelude(images)  # [B, N, D]
        use_gap = self.core_type == "convnext"
        grid_shape = (self.image_prelude.grid_size, self.image_prelude.grid_size)

        if use_gap:
            seq = tokens  # [B, H*W, D]
        else:
            cls_tok = self.cls_token.expand(b, -1, -1).to(dtype=tokens.dtype)
            seq = torch.cat([cls_tok, tokens], dim=1)  # [B, 1+N, D]

        anchor: torch.Tensor | None = None
        if self.vision_prior is not None and self.vision_prior_embed is not None:
            with torch.no_grad():
                img_01 = ((images.float() + 1.0) * 0.5).clamp(0.0, 1.0)
                priors = self.vision_prior(img_01)
            prior_toks = self.vision_prior_embed(priors.to(dtype=images.dtype))
            if use_gap:
                anchor = prior_toks
            else:
                cls_zero = torch.zeros((b, 1, self.d_model), device=images.device, dtype=prior_toks.dtype)
                anchor = torch.cat([cls_zero, prior_toks], dim=1)

        cond = self._task_cond(b, "image_cls", images.device)
        looped = self.loop_engine(
            seq,
            num_loops=num_loops,
            anchor=anchor,
            return_all_outputs=False,
            return_hidden_states=return_all_outputs,
            core_kwargs={"cond": cond, "causal": False, "grid_shape": grid_shape},
        )
        states = looped.hidden_states if return_all_outputs else [looped.final_output]
        if use_gap:
            loop_logits = [self.cls_coda(h.mean(dim=1)) for h in states]
        else:
            loop_logits = [self.cls_coda(h[:, 0, :]) for h in states]
        return UnifiedTaskOutput(
            task="image_cls",
            final_output=loop_logits[-1],
            loop_outputs=loop_logits,
        )

    def forward_image_gen(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        labels: torch.Tensor,
        *,
        num_loops: int | None = None,
        return_all_outputs: bool = True,
        force_drop_mask: torch.Tensor | None = None,
    ) -> UnifiedTaskOutput:
        """Flow-matching velocity prediction for RGB images ``[B, C, H, W]``."""
        b = x_t.shape[0]
        tokens = self.image_prelude(x_t)
        grid_shape = (self.image_prelude.grid_size, self.image_prelude.grid_size)
        cond = (
            self._task_cond(b, "image_gen", x_t.device)
            + self.time_embed(t)
            + self.image_label_embed(labels, force_drop_mask=force_drop_mask)
        )
        looped = self.loop_engine(
            tokens,
            num_loops=num_loops,
            return_all_outputs=False,
            return_hidden_states=return_all_outputs,
            core_kwargs={"cond": cond, "causal": False, "grid_shape": grid_shape},
        )
        states = looped.hidden_states if return_all_outputs else [looped.final_output]
        loop_vels = [self.image_gen_coda(h) for h in states]
        return UnifiedTaskOutput(
            task="image_gen",
            final_output=loop_vels[-1],
            loop_outputs=loop_vels,
        )

    def forward_audio_gen(
        self,
        mel_t: torch.Tensor,
        t: torch.Tensor,
        labels: torch.Tensor,
        *,
        num_loops: int | None = None,
        return_all_outputs: bool = True,
        force_drop_mask: torch.Tensor | None = None,
    ) -> UnifiedTaskOutput:
        """Flow-matching velocity prediction for log-Mel spectrograms ``[B, 1, F, T]``."""
        b = mel_t.shape[0]
        tokens = self.audio_prelude(mel_t)
        grid_shape = (self.audio_prelude.grid_size, self.audio_prelude.grid_size)
        anchor: torch.Tensor | None = None
        if self.hpss_prior is not None and self.audio_prior_embed is not None:
            with torch.no_grad():
                hpss = self.hpss_prior(mel_t)
            anchor = self.audio_prior_embed(hpss.to(dtype=mel_t.dtype))

        cond = (
            self._task_cond(b, "audio_gen", mel_t.device)
            + self.time_embed(t)
            + self.audio_label_embed(labels, force_drop_mask=force_drop_mask)
        )
        looped = self.loop_engine(
            tokens,
            num_loops=num_loops,
            anchor=anchor,
            return_all_outputs=False,
            return_hidden_states=return_all_outputs,
            core_kwargs={"cond": cond, "causal": False, "grid_shape": grid_shape},
        )
        states = looped.hidden_states if return_all_outputs else [looped.final_output]
        loop_vels = [self.audio_gen_coda(h) for h in states]
        return UnifiedTaskOutput(
            task="audio_gen",
            final_output=loop_vels[-1],
            loop_outputs=loop_vels,
        )

    def forward_text_gen(
        self,
        token_ids: torch.Tensor,
        *,
        num_loops: int | None = None,
        return_all_outputs: bool = True,
    ) -> UnifiedTaskOutput:
        """Causal character-level language modeling ``[B, L] -> logits [B, L, V]``."""
        b, seq_len = token_ids.shape
        if seq_len > self.max_text_len:
            raise ValueError(f"Sequence length {seq_len} exceeds max_text_len={self.max_text_len}.")
        tokens = self.text_token_embed(token_ids) + self.text_pos_embed[:, :seq_len, :]
        tokens = self.text_dropout(tokens)
        cond = self._task_cond(b, "text_gen", token_ids.device)
        looped = self.loop_engine(
            tokens,
            num_loops=num_loops,
            return_all_outputs=False,
            return_hidden_states=return_all_outputs,
            core_kwargs={"cond": cond, "causal": True, "grid_shape": None},
        )
        states = looped.hidden_states if return_all_outputs else [looped.final_output]
        loop_logits = [self.text_coda(h) for h in states]
        return UnifiedTaskOutput(
            task="text_gen",
            final_output=loop_logits[-1],
            loop_outputs=loop_logits,
        )

    @torch.no_grad()
    def sample_images(
        self,
        labels: torch.Tensor,
        *,
        num_steps: int = 24,
        num_loops: int | None = None,
        cfg_scale: float = 2.0,
        sampler: Literal["euler", "heun"] = "euler",
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Generate full-color RGB images in ``[-1, 1]`` via Euler or 2nd-order Heun ODE."""
        b = labels.shape[0]
        device = labels.device
        x = (
            torch.randn((b, self.image_channels, self.image_size, self.image_size), device=device)
            if noise is None
            else noise.clone().to(device)
        )
        dt = 1.0 / float(num_steps)
        null_labels = torch.full_like(labels, fill_value=self.image_label_embed.null_class_id)

        def _guided_v(state: torch.Tensor, t_val: float) -> torch.Tensor:
            t = torch.full((b,), fill_value=t_val, device=device)
            v_cond = self.forward_image_gen(
                state, t, labels, num_loops=num_loops, return_all_outputs=False
            ).final_output
            if cfg_scale > 1.0:
                v_uncond = self.forward_image_gen(
                    state, t, null_labels, num_loops=num_loops, return_all_outputs=False
                ).final_output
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
        if self.image_clamp_range is not None:
            return x.clamp(-self.image_clamp_range, self.image_clamp_range)
        return x

    @torch.no_grad()
    def sample_audio(
        self,
        labels: torch.Tensor,
        *,
        num_steps: int = 24,
        num_loops: int | None = None,
        cfg_scale: float = 2.0,
        sampler: Literal["euler", "heun"] = "euler",
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Generate log-Mel spectrograms in ``[-1, 1]`` via Euler or 2nd-order Heun ODE."""
        b = labels.shape[0]
        device = labels.device
        x = (
            torch.randn((b, 1, self.mel_size, self.mel_size), device=device)
            if noise is None
            else noise.clone().to(device)
        )
        dt = 1.0 / float(num_steps)
        null_labels = torch.full_like(labels, fill_value=self.audio_label_embed.null_class_id)

        def _guided_v(state: torch.Tensor, t_val: float) -> torch.Tensor:
            t = torch.full((b,), fill_value=t_val, device=device)
            v_cond = self.forward_audio_gen(
                state, t, labels, num_loops=num_loops, return_all_outputs=False
            ).final_output
            if cfg_scale > 1.0:
                v_uncond = self.forward_audio_gen(
                    state, t, null_labels, num_loops=num_loops, return_all_outputs=False
                ).final_output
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
    def generate_text(
        self,
        prompt_ids: torch.Tensor,
        *,
        max_new_tokens: int = 80,
        temperature: float = 0.8,
        top_k: int = 16,
        num_loops: int | None = None,
    ) -> torch.Tensor:
        """Autoregressively generate text tokens using the shared looped core."""
        generated = prompt_ids.clone()
        for _ in range(max_new_tokens):
            ctx = generated[:, -self.max_text_len :]
            logits = self.forward_text_gen(
                ctx, num_loops=num_loops, return_all_outputs=False
            ).final_output[:, -1, :].float()
            if temperature <= 0.0:
                next_tok = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if 0 < top_k < logits.shape[-1]:
                    vals, _ = torch.topk(logits, k=top_k, dim=-1)
                    cutoff = vals[:, -1:]
                    logits = torch.where(logits < cutoff, torch.full_like(logits, float("-inf")), logits)
                probs = torch.softmax(logits, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)
            generated = torch.cat([generated, next_tok], dim=1)
        return generated
