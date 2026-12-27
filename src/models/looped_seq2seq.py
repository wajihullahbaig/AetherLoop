"""Milestone 3: Multi-Modal Pretrained Looped Seq2Seq (``LoopedT5Seq2Seq``).

Retrofits a pretrained T5 encoder-decoder backbone (default: ``t5-small``, ~60M)
into an **identity-preserving depth-recurrent Seq2Seq model** with:
  - ``Prelude (first p encoder blocks) -> Core (middle c blocks, x T) -> Coda (last q blocks)``
  - **Strict 0.0 init identity:** pass ``t = 1`` matches the untouched pretrained
    model bit-for-bit, and passes ``t = 2..T`` use zero-initialized residual gates
    (``tanh(loop_alpha[t])``) + zero-initialized ``h_0`` input injection +
    zero-initialized ``PerLoopLoRALinear`` adapters so ``h_T == h_1`` at step 0
    while receiving immediate non-zero gradients from step 1.
  - **Truncated BPTT (``bptt_steps``)** and **randomized loop depth
    (``train_loop_range``)** so deeper test-time loops (``T = 6, 8, ...``) run at
    constant VRAM and extrapolate cleanly.
  - **Multi-Modal Prefix Projectors** (``vision_tokens`` from SD-VAE / DINOv2,
    ``audio_tokens`` from log-Mel frames) feeding directly into the shared looped
    bidirectional encoder.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from transformers import T5Config, T5ForConditionalGeneration
from transformers.modeling_outputs import BaseModelOutput

from src.core.lora import PerLoopLoRALinear


class ModalityPrefixProjector(nn.Module):
    """Projects continuous modality tokens ``[B, N, D_in]`` into T5 ``d_model`` space."""

    def __init__(self, in_dim: int, d_model: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.d_model = int(d_model)
        self.proj = nn.Sequential(
            nn.LayerNorm(self.in_dim),
            nn.Linear(self.in_dim, self.d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.d_model, self.d_model),
        )
        self.type_embed = nn.Parameter(torch.zeros(1, 1, self.d_model))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.ndim != 3 or tokens.shape[-1] != self.in_dim:
            raise ValueError(
                f"Expected tokens [B, N, {self.in_dim}], got {tuple(tokens.shape)}."
            )
        return self.proj(tokens) + self.type_embed.to(dtype=tokens.dtype)


@dataclass
class LoopedSeq2SeqOutput:
    """Structured output returned by ``LoopedT5Seq2Seq.forward``."""

    loss: torch.Tensor | None
    logits: torch.Tensor | None
    encoder_hidden_states: torch.Tensor
    loop_losses: dict[str, float]
    loop_hidden_states: list[torch.Tensor]
    num_loops_used: int


class LoopedT5Seq2Seq(nn.Module):
    """Identity-preserving Looped T5 Seq2Seq with optional vision/audio prefix projectors.

    Input:
        input_ids:      ``[B, L_txt]`` text token IDs (optional if modality prefix given)
        attention_mask: ``[B, L_txt]`` 1=keep, 0=pad
        labels:         optional ``[B, L_tgt]`` target token IDs (``-100`` ignored)
        vision_tokens:  optional ``[B, N_vis, vision_in_dim]``
        audio_tokens:   optional ``[B, N_aud, audio_in_dim]``
    Output:
        ``LoopedSeq2SeqOutput`` with ``loss``, ``logits``, ``encoder_hidden_states``,
        and optional per-loop diagnostics.
    """

    def __init__(
        self,
        model_name: str = "t5-small",
        *,
        config_override: T5Config | None = None,
        local_files_only: bool = True,
        prelude_layers: int = 1,
        coda_layers: int = 1,
        default_num_loops: int = 4,
        max_loops: int = 16,
        train_loop_range: tuple[int, int] | None = None,
        bptt_steps: int | None = None,
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.05,
        apply_encoder_lora: bool = True,
        apply_decoder_lora: bool = True,
        share_loop_alpha: bool = True,
        share_loop_lora: bool = False,
        freeze_base: bool = True,
        vision_in_dim: int | None = None,
        audio_in_dim: int | None = None,
    ) -> None:
        super().__init__()
        if default_num_loops < 1:
            raise ValueError(f"default_num_loops must be >= 1, got {default_num_loops}.")
        if bptt_steps is not None and int(bptt_steps) < 1:
            raise ValueError(f"bptt_steps must be >= 1 or None, got {bptt_steps}.")
        if train_loop_range is not None:
            lo, hi = int(train_loop_range[0]), int(train_loop_range[1])
            if lo < 1 or hi < lo:
                raise ValueError(
                    f"train_loop_range must satisfy 1 <= lo <= hi, got {train_loop_range}."
                )
            train_loop_range = (lo, hi)

        if config_override is not None:
            self.t5 = T5ForConditionalGeneration(config_override)
        else:
            self.t5 = T5ForConditionalGeneration.from_pretrained(
                model_name, local_files_only=local_files_only
            )

        self.model_name = model_name
        self.d_model = int(self.t5.config.d_model)
        self.default_num_loops = int(default_num_loops)
        self.max_loops = int(max_loops)
        self.share_loop_alpha = bool(share_loop_alpha)
        self.share_loop_lora = bool(share_loop_lora)
        self.bptt_steps: int | None = None if bptt_steps is None else int(bptt_steps)
        self.train_loop_range: tuple[int, int] | None = train_loop_range

        num_enc_layers = len(self.t5.encoder.block)
        if prelude_layers < 0 or coda_layers < 0 or (prelude_layers + coda_layers) >= num_enc_layers:
            raise ValueError(
                f"Invalid split prelude={prelude_layers}, coda={coda_layers} for "
                f"{num_enc_layers} encoder layers (core must have >= 1 layer)."
            )
        self.prelude_layers = int(prelude_layers)
        self.coda_layers = int(coda_layers)
        self.core_start = self.prelude_layers
        self.core_end = num_enc_layers - self.coda_layers

        if freeze_base:
            for p in self.t5.parameters():
                p.requires_grad = False

        # Inject PerLoopLoRALinear into encoder core self-attention (q, v)
        self.encoder_lora_modules: list[PerLoopLoRALinear] = []
        enc_lora_slots = 1 if self.share_loop_lora else max_loops
        if apply_encoder_lora and lora_rank > 0:
            for idx in range(self.core_start, self.core_end):
                self_attn = self.t5.encoder.block[idx].layer[0].SelfAttention
                for proj_name in ("q", "v"):
                    base_lin = getattr(self_attn, proj_name)
                    if isinstance(base_lin, nn.Linear):
                        wrapped = PerLoopLoRALinear(
                            base_lin,
                            rank=lora_rank,
                            alpha=lora_alpha,
                            max_loops=enc_lora_slots,
                            dropout=lora_dropout,
                            freeze_base=freeze_base,
                        )
                        setattr(self_attn, proj_name, wrapped)
                        self.encoder_lora_modules.append(wrapped)

        # Optional fixed-slot LoRA (slot 1) on decoder self & cross attention (q, v)
        self.decoder_lora_modules: list[PerLoopLoRALinear] = []
        if apply_decoder_lora and lora_rank > 0:
            for dec_block in self.t5.decoder.block:
                for sub_idx in (0, 1):
                    attn_mod = getattr(dec_block.layer[sub_idx], "SelfAttention", None)
                    if attn_mod is None:
                        attn_mod = getattr(dec_block.layer[sub_idx], "EncDecAttention", None)
                    if attn_mod is None:
                        continue
                    for proj_name in ("q", "v"):
                        base_lin = getattr(attn_mod, proj_name)
                        if isinstance(base_lin, nn.Linear):
                            wrapped = PerLoopLoRALinear(
                                base_lin,
                                rank=lora_rank,
                                alpha=lora_alpha,
                                max_loops=1,
                                dropout=lora_dropout,
                                freeze_base=freeze_base,
                            )
                            wrapped.set_active_loop(1)
                            setattr(attn_mod, proj_name, wrapped)
                            self.decoder_lora_modules.append(wrapped)

        # Identity-preserving loop controls (zero-initialized!)
        if self.share_loop_alpha:
            self.loop_alpha = nn.Parameter(torch.zeros(1))
        else:
            self.loop_alpha = nn.Parameter(torch.zeros(self.max_loops + 1))
        self.inject_alpha = nn.Parameter(torch.zeros(1))
        self.loop_step_embed = nn.Embedding(self.max_loops + 1, self.d_model)
        nn.init.zeros_(self.loop_step_embed.weight)
        self.loop_gate = nn.Linear(2 * self.d_model, self.d_model)
        nn.init.zeros_(self.loop_gate.weight)
        nn.init.zeros_(self.loop_gate.bias)

        # Optional multi-modal prefix projectors
        self.vision_proj: ModalityPrefixProjector | None = (
            ModalityPrefixProjector(vision_in_dim, self.d_model, dropout=lora_dropout)
            if vision_in_dim is not None
            else None
        )
        self.audio_proj: ModalityPrefixProjector | None = (
            ModalityPrefixProjector(audio_in_dim, self.d_model, dropout=lora_dropout)
            if audio_in_dim is not None
            else None
        )

    def _set_encoder_loop_slot(self, loop_idx: int) -> None:
        if self.share_loop_lora:
            clamped = 1
        else:
            clamped = min(max(int(loop_idx), 1), self.max_loops)
        for mod in self.encoder_lora_modules:
            mod.set_active_loop(clamped)

    def parameter_breakdown(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "total_params": total,
            "trainable_params": trainable,
            "frozen_params": total - trainable,
        }

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> LoopedT5Seq2Seq:
        m_cfg = config.get("model", {})
        loop_range = m_cfg.get("train_loop_range", None)
        return cls(
            model_name=str(m_cfg.get("model_name", "t5-small")),
            local_files_only=bool(m_cfg.get("local_files_only", True)),
            prelude_layers=int(m_cfg.get("prelude_layers", 1)),
            coda_layers=int(m_cfg.get("coda_layers", 1)),
            default_num_loops=int(m_cfg.get("num_loops", 4)),
            max_loops=int(m_cfg.get("max_loops", 16)),
            train_loop_range=tuple(loop_range) if loop_range is not None else None,
            bptt_steps=m_cfg.get("bptt_steps", None),
            lora_rank=int(m_cfg.get("lora_rank", 8)),
            lora_alpha=float(m_cfg.get("lora_alpha", 16.0)),
            lora_dropout=float(m_cfg.get("lora_dropout", 0.05)),
            apply_encoder_lora=bool(m_cfg.get("apply_encoder_lora", True)),
            apply_decoder_lora=bool(m_cfg.get("apply_decoder_lora", True)),
            share_loop_alpha=bool(m_cfg.get("share_loop_alpha", True)),
            share_loop_lora=bool(m_cfg.get("share_loop_lora", False)),
            freeze_base=bool(m_cfg.get("freeze_base", True)),
            vision_in_dim=m_cfg.get("vision_in_dim", None),
            audio_in_dim=m_cfg.get("audio_in_dim", None),
        )

    def _build_inputs_and_mask(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        vision_tokens: torch.Tensor | None = None,
        audio_tokens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        embeds_list: list[torch.Tensor] = []
        masks_list: list[torch.Tensor] = []

        if vision_tokens is not None:
            if self.vision_proj is None:
                raise ValueError("vision_tokens provided but vision_in_dim was None.")
            v_emb = self.vision_proj(vision_tokens)
            embeds_list.append(v_emb)
            masks_list.append(
                torch.ones((v_emb.shape[0], v_emb.shape[1]), dtype=torch.long, device=v_emb.device)
            )

        if audio_tokens is not None:
            if self.audio_proj is None:
                raise ValueError("audio_tokens provided but audio_in_dim was None.")
            a_emb = self.audio_proj(audio_tokens)
            embeds_list.append(a_emb)
            masks_list.append(
                torch.ones((a_emb.shape[0], a_emb.shape[1]), dtype=torch.long, device=a_emb.device)
            )

        if input_ids is not None:
            t_emb = self.t5.encoder.embed_tokens(input_ids)
            embeds_list.append(t_emb)
            if attention_mask is None:
                masks_list.append(torch.ones_like(input_ids, dtype=torch.long))
            else:
                masks_list.append(attention_mask.to(dtype=torch.long, device=input_ids.device))

        if not embeds_list:
            raise ValueError("Provide at least one of input_ids, vision_tokens, or audio_tokens.")

        inputs_embeds = torch.cat(embeds_list, dim=1)
        combined_mask = torch.cat(masks_list, dim=1)
        return inputs_embeds, combined_mask

    def _run_block(
        self,
        block: nn.Module,
        hidden_states: torch.Tensor,
        extended_mask: torch.Tensor,
        position_bias: torch.Tensor | None,
        cache_position: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out = block(
            hidden_states,
            attention_mask=extended_mask,
            position_bias=position_bias,
            use_cache=False,
            output_attentions=False,
            return_dict=True,
            cache_position=cache_position,
        )
        # In transformers T5Stack with use_cache=False, out = (hidden_states, position_bias)
        return out[0], out[1]

    def encode_looped(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        *,
        vision_tokens: torch.Tensor | None = None,
        audio_tokens: torch.Tensor | None = None,
        num_loops: int | None = None,
        return_all_states: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], int]:
        """Run ``Prelude -> Core (x T) -> Coda`` on the T5 encoder.

        Returns:
            ``(final_hidden_states, combined_attention_mask, loop_hidden_states, steps_used)``
        """
        if num_loops is not None:
            steps = int(num_loops)
        elif self.training and self.train_loop_range is not None:
            lo, hi = self.train_loop_range
            steps = int(torch.randint(lo, hi + 1, (1,)).item())
        else:
            steps = self.default_num_loops
        if steps < 1:
            raise ValueError(f"num_loops must be >= 1, got {steps}.")

        use_tbptt = (
            self.training
            and torch.is_grad_enabled()
            and self.bptt_steps is not None
            and 0 < self.bptt_steps < steps
        )
        grad_start_step = (steps - int(self.bptt_steps) + 1) if use_tbptt else 1  # type: ignore[arg-type]

        inputs_embeds, combined_mask = self._build_inputs_and_mask(
            input_ids=input_ids,
            attention_mask=attention_mask,
            vision_tokens=vision_tokens,
            audio_tokens=audio_tokens,
        )
        encoder = self.t5.encoder
        hidden_states = encoder.dropout(inputs_embeds)
        extended_mask = encoder.get_extended_attention_mask(
            combined_mask, combined_mask.shape
        )
        cache_position = torch.arange(
            combined_mask.shape[1], device=hidden_states.device, dtype=torch.long
        )
        position_bias: torch.Tensor | None = None

        # Prelude (runs once)
        for i in range(self.core_start):
            hidden_states, position_bias = self._run_block(
                encoder.block[i], hidden_states, extended_mask, position_bias, cache_position
            )
        h_0 = hidden_states
        h = h_0

        loop_hidden_states: list[torch.Tensor] = []

        def _apply_coda(state: torch.Tensor, pos_bias: torch.Tensor | None) -> torch.Tensor:
            out_h = state
            pb = pos_bias
            for i in range(self.core_end, len(encoder.block)):
                out_h, pb = self._run_block(
                    encoder.block[i], out_h, extended_mask, pb, cache_position
                )
            out_h = encoder.final_layer_norm(out_h)
            out_h = encoder.dropout(out_h)
            return out_h

        for step_idx in range(1, steps + 1):
            in_no_grad = use_tbptt and step_idx < grad_start_step
            if use_tbptt and step_idx == grad_start_step:
                h = h.detach()
                if position_bias is not None:
                    position_bias = position_bias.detach()
                torch.clear_autocast_cache()

            self._set_encoder_loop_slot(step_idx)
            clamped = min(step_idx, self.max_loops)

            if step_idx == 1:
                # Strict identity path matching base pretrained T5 encoder on pass 1.
                ctx = torch.no_grad() if in_no_grad else torch.enable_grad()
                with ctx:
                    h_cand = h
                    pb_step = position_bias
                    for i in range(self.core_start, self.core_end):
                        h_cand, pb_step = self._run_block(
                            encoder.block[i], h_cand, extended_mask, pb_step, cache_position
                        )
                    h = h_cand
                    position_bias = pb_step
                    if return_all_states:
                        loop_hidden_states.append(_apply_coda(h, position_bias))
            else:
                ctx = torch.no_grad() if in_no_grad else torch.enable_grad()
                with ctx:
                    idx_t = torch.tensor(clamped, device=h.device, dtype=torch.long)
                    step_emb = self.loop_step_embed(idx_t).unsqueeze(0).to(dtype=h.dtype)
                    h_in = h + torch.tanh(self.inject_alpha).to(dtype=h.dtype) * h_0 + step_emb
                    h_cand = h_in
                    pb_step = position_bias
                    for i in range(self.core_start, self.core_end):
                        h_cand, pb_step = self._run_block(
                            encoder.block[i], h_cand, extended_mask, pb_step, cache_position
                        )
                    delta = h_cand - h
                    gate = torch.sigmoid(
                        self.loop_gate(torch.cat([h, delta], dim=-1))
                    )
                    alpha_param = self.loop_alpha[0] if self.share_loop_alpha else self.loop_alpha[clamped]
                    alpha = torch.tanh(alpha_param).to(dtype=h.dtype)
                    h = h + alpha * gate * delta
                    position_bias = pb_step
                    if return_all_states:
                        loop_hidden_states.append(_apply_coda(h, position_bias))

        if return_all_states:
            final_h = loop_hidden_states[-1]
        else:
            final_h = _apply_coda(h, position_bias)

        return final_h, combined_mask, loop_hidden_states, steps

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        *,
        vision_tokens: torch.Tensor | None = None,
        audio_tokens: torch.Tensor | None = None,
        num_loops: int | None = None,
        return_all_outputs: bool = False,
    ) -> LoopedSeq2SeqOutput:
        """Run looped encoder and pretrained T5 decoder."""
        final_h, combined_mask, loop_h_list, steps = self.encode_looped(
            input_ids=input_ids,
            attention_mask=attention_mask,
            vision_tokens=vision_tokens,
            audio_tokens=audio_tokens,
            num_loops=num_loops,
            return_all_states=return_all_outputs,
        )

        out = self.t5(
            encoder_outputs=BaseModelOutput(last_hidden_state=final_h),
            attention_mask=combined_mask,
            labels=labels,
            return_dict=True,
        )
        loop_losses: dict[str, float] = {}
        if return_all_outputs and labels is not None:
            for t_idx, h_t in enumerate(loop_h_list, start=1):
                if t_idx == len(loop_h_list):
                    loop_losses[f"loop_loss_t{t_idx}"] = float(out.loss.detach().item())
                else:
                    with torch.no_grad():
                        o_t = self.t5(
                            encoder_outputs=BaseModelOutput(last_hidden_state=h_t),
                            attention_mask=combined_mask,
                            labels=labels,
                            return_dict=True,
                        )
                        loop_losses[f"loop_loss_t{t_idx}"] = float(o_t.loss.detach().item())

        return LoopedSeq2SeqOutput(
            loss=out.loss,
            logits=out.logits,
            encoder_hidden_states=final_h,
            loop_losses=loop_losses,
            loop_hidden_states=loop_h_list,
            num_loops_used=steps,
        )

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        *,
        vision_tokens: torch.Tensor | None = None,
        audio_tokens: torch.Tensor | None = None,
        num_loops: int | None = None,
        max_new_tokens: int = 16,
        **generate_kwargs: Any,
    ) -> torch.Tensor:
        """Autoregressively decode tokens conditioned on looped encoder states."""
        final_h, combined_mask, _, _ = self.encode_looped(
            input_ids=input_ids,
            attention_mask=attention_mask,
            vision_tokens=vision_tokens,
            audio_tokens=audio_tokens,
            num_loops=num_loops,
            return_all_states=False,
        )
        return self.t5.generate(
            encoder_outputs=BaseModelOutput(last_hidden_state=final_h),
            attention_mask=combined_mask,
            max_new_tokens=max_new_tokens,
            **generate_kwargs,
        )
