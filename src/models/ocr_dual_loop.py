"""Phase 2: Dual-Space Looped OCR (Pixel-Space IGSL + Token-Space Masked Diffusion).

Couples two weight-tied recurrent-depth loops sharing ``src.core.LoopedBlock``:
  1. **Pixel Space (``VisionIGSL``):** Reuses Phase 1's classical-prior iterative
     dewarping network to straighten skewed/curved text crops via ``F.grid_sample``.
  2. **Token Space (``MaskedDiffusionTextDecoder``):** Bidirectional weight-tied
     transformer decoder with cross-attention to the straightened visual sequence,
     unmasking high-confidence anchor characters first and resolving smudged
     characters bidirectionally.

Also provides ``AutoregressiveOCRBaseline`` (standard causal left-to-right
decoder) for fair CER/WER benchmarking in Milestone 2.3.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.core import LoopedBlock
from src.core.looped_block import GateMode
from src.models.vision_igsl import IGSLOutput, VisionIGSL

if TYPE_CHECKING:
    from src.data.ocr_dataset import OCRTokenizer

DEFAULT_MASK_TOKEN_ID: int = 1
DEFAULT_BOS_TOKEN_ID: int = 2


def apply_random_token_mask(
    tokens: torch.Tensor,
    mask_token_id: int = DEFAULT_MASK_TOKEN_ID,
    min_mask_ratio: float = 0.15,
    max_mask_ratio: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Randomly mask positions across ``tokens`` for masked-diffusion training.

    Samples an independent mask ratio ``r ~ U(min_mask_ratio, max_mask_ratio)``
    per sequence in the batch, guaranteeing at least one masked position per row.

    Input:
        tokens: ``[B, L]`` int64 ground-truth token IDs (including trailing ``PAD_ID``)
    Output:
        masked_tokens: ``[B, L]`` int64 with masked slots replaced by ``mask_token_id``
        mask_bool:     ``[B, L]`` bool tensor (True where position was masked)
    """
    b, seq_len = tokens.shape
    device = tokens.device
    ratios = torch.empty((b, 1), device=device).uniform_(min_mask_ratio, max_mask_ratio)
    rand = torch.rand((b, seq_len), device=device)
    mask_bool = rand < ratios

    # Ensure every sample has at least one masked token so masked loss is always defined.
    empty_rows = ~mask_bool.any(dim=1)
    if empty_rows.any():
        rand_pos = torch.randint(0, seq_len, (int(empty_rows.sum().item()),), device=device)
        mask_bool[empty_rows, rand_pos] = True

    masked_tokens = tokens.clone()
    masked_tokens[mask_bool] = mask_token_id
    return masked_tokens, mask_bool


class VisualSequenceEncoder(nn.Module):
    """Compact CNN stem converting a straightened text crop into visual memory tokens.

    Input:  ``[B, C, H, W]`` (e.g. ``[B, 3, 32, 128]``)
    Output: ``[B, N_vis, d_model]`` (downsampled by 8x in H and 4x in W, then flattened)
    """

    def __init__(
        self,
        in_channels: int = 3,
        d_model: int = 192,
        max_visual_tokens: int = 256,
    ) -> None:
        super().__init__()
        mid = max(32, d_model // 2)
        self.conv = nn.Sequential(
            # 32x128 -> 16x64
            nn.Conv2d(in_channels, mid, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, mid),
            nn.GELU(),
            # 16x64 -> 8x32
            nn.Conv2d(mid, d_model, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, d_model),
            nn.GELU(),
            # 8x32 -> 4x32 (preserve horizontal resolution for crisp character separation)
            nn.Conv2d(d_model, d_model, kernel_size=3, stride=(2, 1), padding=1),
            nn.GroupNorm(8, d_model),
            nn.GELU(),
            # 4x32 -> 2x32
            nn.Conv2d(d_model, d_model, kernel_size=3, stride=(2, 1), padding=1),
            nn.GroupNorm(8, d_model),
            nn.GELU(),
        )
        self.pos_embed = nn.Parameter(torch.randn(1, max_visual_tokens, d_model) * 0.02)
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.conv(x)  # [B, D, H', W']
        b, d, h_p, w_p = feat.shape
        seq = feat.flatten(2).transpose(1, 2)  # [B, H'*W', D]
        n_vis = seq.shape[1]
        if n_vis <= self.pos_embed.shape[1]:
            pos = self.pos_embed[:, :n_vis, :]
        else:
            pos = F.interpolate(
                self.pos_embed.transpose(1, 2),
                size=n_vis,
                mode="linear",
                align_corners=False,
            ).transpose(1, 2)
        return self.out_norm(seq + pos)


class CrossAttnTransformerCore(nn.Module):
    """Weight-tied bidirectional (or causal) Transformer block with visual cross-attention.

    Input:
        x:      ``[B, L, D]`` token hidden states
        memory: ``[B, N_vis, D]`` visual encoder tokens
    Output:
        delta:  ``[B, L, D]`` residual update proposed by the core
    """

    def __init__(
        self,
        d_model: int = 192,
        n_heads: int = 6,
        ffn_mult: int = 3,
        dropout: float = 0.1,
        causal: bool = False,
    ) -> None:
        super().__init__()
        self.causal = bool(causal)
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm3 = nn.LayerNorm(d_model)
        hidden = d_model * ffn_mult
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        attn_mask: torch.Tensor | None = None
        if self.causal:
            seq_len = x.shape[1]
            attn_mask = torch.triu(
                torch.full((seq_len, seq_len), float("-inf"), device=x.device, dtype=x.dtype),
                diagonal=1,
            )

        h = self.norm1(x)
        sa_out, _ = self.self_attn(h, h, h, attn_mask=attn_mask, need_weights=False)
        x = x + sa_out

        h2 = self.norm2(x)
        ca_out, _ = self.cross_attn(h2, memory, memory, need_weights=False)
        x = x + ca_out

        return self.ffn(self.norm3(x))


class TokenPrelude(nn.Module):
    """Maps integer token IDs ``[B, L]`` to positioned embeddings ``[B, L, D]``."""

    def __init__(self, vocab_size: int, max_text_len: int, d_model: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.token_embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, max_text_len, d_model) * 0.02)
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(d_model)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        seq_len = token_ids.shape[1]
        emb = self.token_embed(token_ids) * self.scale
        return self.dropout(emb + self.pos_embed[:, :seq_len, :])


@dataclass
class DualOCRForwardOutput:
    """Outputs of ``DualSpaceLoopedOCR.forward`` for dual-space Deep Supervision."""

    vision_output: IGSLOutput
    final_logits: torch.Tensor          # [B, L, V]
    loop_logits: list[torch.Tensor]     # [logits_1, ..., logits_{T_txt}]


@dataclass
class DualOCRDecodeResult:
    """Outputs of iterative confidence-based masked-diffusion decoding."""

    vision_output: IGSLOutput
    final_tokens: torch.Tensor          # [B, L]
    unmasking_history: list[torch.Tensor]  # [step_0_all_mask, step_1, ..., step_K]
    decoded_texts: list[str]


class DualSpaceLoopedOCR(nn.Module):
    """Dual-Space Looped OCR: Pixel-space ``VisionIGSL`` + Token-space Masked Diffusion.

    Input:
        warped_image:  ``[B, C, H, W]`` skewed/degraded text crop
        masked_tokens: ``[B, L]`` int64 partially/fully masked token sequence
    Output:
        ``DualOCRForwardOutput`` containing pixel-space warp loops and token-space
        per-loop vocabulary logits ``[B, L, V]``.
    """

    def __init__(
        self,
        vocab_size: int,
        max_text_len: int = 16,
        in_channels: int = 3,
        vision_hidden_channels: int = 48,
        vision_num_loops: int = 3,
        vision_core_dilation: int = 2,
        vision_num_groups: int = 8,
        vision_max_displacement: float = 0.4,
        num_pyramid_levels: int = 3,
        use_sobel: bool = True,
        use_hessian: bool = True,
        d_model: int = 192,
        n_heads: int = 6,
        ffn_mult: int = 3,
        text_num_loops: int = 4,
        dropout: float = 0.1,
        gate_mode: GateMode = "residual",
        gate_bias_init: float = 0.0,
        check_finite: bool = False,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.max_text_len = int(max_text_len)

        # Space 1: Reuse Phase 1 VisionIGSL for iterative pixel-space dewarping
        self.vision_dewarper = VisionIGSL(
            in_channels=in_channels,
            hidden_channels=vision_hidden_channels,
            default_num_loops=vision_num_loops,
            num_pyramid_levels=num_pyramid_levels,
            use_sobel=use_sobel,
            use_hessian=use_hessian,
            max_displacement=vision_max_displacement,
            core_dilation=vision_core_dilation,
            num_groups=vision_num_groups,
            gate_mode=gate_mode,
            gate_bias_init=gate_bias_init,
            check_finite=check_finite,
        )

        self.visual_encoder = VisualSequenceEncoder(
            in_channels=in_channels,
            d_model=d_model,
        )

        # Space 2: Bidirectional masked-diffusion text decoder via shared LoopedBlock
        text_prelude = TokenPrelude(
            vocab_size=vocab_size,
            max_text_len=max_text_len,
            d_model=d_model,
            dropout=dropout,
        )
        text_core = CrossAttnTransformerCore(
            d_model=d_model,
            n_heads=n_heads,
            ffn_mult=ffn_mult,
            dropout=dropout,
            causal=False,
        )
        text_coda = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, vocab_size),
        )
        self.text_loop = LoopedBlock(
            prelude=text_prelude,
            core=text_core,
            coda=text_coda,
            hidden_dim=d_model,
            default_num_loops=text_num_loops,
            channel_dim=-1,
            injection_mode="add",
            inject_prelude=True,
            gate_mode=gate_mode,
            gate_bias_init=gate_bias_init,
            check_finite=check_finite,
        )

    @property
    def core(self) -> nn.Module:
        """Expose the recurrent text core for core gradient-norm monitoring."""
        return self.text_loop.core

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        vocab_size: int,
    ) -> DualSpaceLoopedOCR:
        """Instantiate ``DualSpaceLoopedOCR`` from a resolved Phase 2 YAML config."""
        p_cfg = config.get("priors", {})
        d_cfg = config.get("dataset", {})
        m_cfg = config.get("model", {})
        n_cfg = config.get("numerics", {})
        return cls(
            vocab_size=vocab_size,
            max_text_len=int(d_cfg.get("max_text_len", 16)),
            in_channels=int(m_cfg.get("in_channels", 3)),
            vision_hidden_channels=int(m_cfg.get("vision_hidden_channels", 48)),
            vision_num_loops=int(m_cfg.get("vision_num_loops", 3)),
            vision_core_dilation=int(m_cfg.get("vision_core_dilation", 2)),
            vision_num_groups=int(m_cfg.get("vision_num_groups", 8)),
            vision_max_displacement=float(m_cfg.get("vision_max_displacement", 0.4)),
            num_pyramid_levels=int(p_cfg.get("num_pyramid_levels", 3)),
            use_sobel=bool(p_cfg.get("use_sobel", True)),
            use_hessian=bool(p_cfg.get("use_hessian", True)),
            d_model=int(m_cfg.get("d_model", 192)),
            n_heads=int(m_cfg.get("n_heads", 6)),
            ffn_mult=int(m_cfg.get("ffn_mult", 3)),
            text_num_loops=int(m_cfg.get("text_num_loops", 4)),
            dropout=float(m_cfg.get("dropout", 0.1)),
            gate_mode=m_cfg.get("gate_mode", "residual"),
            gate_bias_init=float(m_cfg.get("gate_bias_init", 0.0)),
            check_finite=bool(n_cfg.get("check_finite_activations", False)),
        )

    def forward(
        self,
        warped_image: torch.Tensor,
        masked_tokens: torch.Tensor,
        *,
        vision_num_loops: int | None = None,
        text_num_loops: int | None = None,
        return_all_outputs: bool = True,
    ) -> DualOCRForwardOutput:
        """Run pixel-space IGSL dewarping followed by token-space bidirectional looping."""
        vis_out = self.vision_dewarper(
            warped_image,
            num_loops=vision_num_loops,
            return_all_outputs=return_all_outputs,
        )
        visual_memory = self.visual_encoder(vis_out.final_warped)

        text_out = self.text_loop(
            masked_tokens,
            num_loops=text_num_loops,
            return_all_outputs=return_all_outputs,
            core_kwargs={"memory": visual_memory},
        )
        return DualOCRForwardOutput(
            vision_output=vis_out,
            final_logits=text_out.final_output,
            loop_logits=text_out.loop_outputs,
        )

    @torch.no_grad()
    def decode_iterative(
        self,
        warped_image: torch.Tensor,
        tokenizer: OCRTokenizer,
        *,
        unmask_steps: int = 4,
        vision_num_loops: int | None = None,
        text_num_loops: int | None = None,
    ) -> DualOCRDecodeResult:
        """Iteratively unmask high-confidence anchor tokens from an all-``<mask>`` state.

        Returns both the final decoded strings and the full step-by-step unmasking
        history for qualitative visualization in Milestone 2.4.
        """
        if unmask_steps < 1:
            raise ValueError(f"unmask_steps must be >= 1, got {unmask_steps}.")

        b = warped_image.shape[0]
        device = warped_image.device

        vis_out = self.vision_dewarper(
            warped_image,
            num_loops=vision_num_loops,
            return_all_outputs=True,
        )
        visual_memory = self.visual_encoder(vis_out.final_warped)

        tokens = torch.full(
            (b, self.max_text_len),
            fill_value=tokenizer.MASK_ID,
            dtype=torch.long,
            device=device,
        )
        history: list[torch.Tensor] = [tokens.clone().cpu()]

        for step in range(1, unmask_steps + 1):
            text_out = self.text_loop(
                tokens,
                num_loops=text_num_loops,
                return_all_outputs=False,
                core_kwargs={"memory": visual_memory},
            )
            logits = text_out.final_output.float()  # [B, L, V]
            # Never predict <mask>, <bos>, or <eos> as final decoded tokens.
            logits[:, :, tokenizer.MASK_ID] = float("-inf")
            logits[:, :, tokenizer.BOS_ID] = float("-inf")
            logits[:, :, tokenizer.EOS_ID] = float("-inf")

            probs = torch.softmax(logits, dim=-1)
            confidences, pred_ids = probs.max(dim=-1)  # [B, L]

            still_masked = tokens == tokenizer.MASK_ID
            if not still_masked.any():
                history.append(tokens.clone().cpu())
                continue

            if step == unmask_steps:
                # Final step: unmask all remaining masked positions.
                tokens = torch.where(still_masked, pred_ids, tokens)
            else:
                # Unmask top-k highest-confidence currently masked positions per sample.
                target_remaining = int(
                    round(self.max_text_len * (1.0 - step / float(unmask_steps)))
                )
                for row in range(b):
                    masked_indices = torch.nonzero(still_masked[row], as_tuple=False).squeeze(-1)
                    num_masked = int(masked_indices.numel())
                    k_unmask = max(1, num_masked - target_remaining)
                    if k_unmask >= num_masked:
                        tokens[row, masked_indices] = pred_ids[row, masked_indices]
                    else:
                        row_conf = confidences[row, masked_indices]
                        top_local = torch.topk(row_conf, k=k_unmask).indices
                        chosen = masked_indices[top_local]
                        tokens[row, chosen] = pred_ids[row, chosen]

            history.append(tokens.clone().cpu())

        decoded_texts = [tokenizer.decode(tokens[i]) for i in range(b)]
        return DualOCRDecodeResult(
            vision_output=vis_out,
            final_tokens=tokens,
            unmasking_history=history,
            decoded_texts=decoded_texts,
        )


class AutoregressiveOCRBaseline(nn.Module):
    """Standard single-pass causal (left-to-right) Transformer OCR baseline for Milestone 2.3.

    Uses the same ``VisualSequenceEncoder`` (no pixel-space IGSL loop, no bidirectional
    token loop) so CER/WER comparisons against ``DualSpaceLoopedOCR`` are fair.
    """

    def __init__(
        self,
        vocab_size: int,
        max_text_len: int = 16,
        in_channels: int = 3,
        d_model: int = 192,
        n_heads: int = 6,
        ffn_mult: int = 3,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.max_text_len = int(max_text_len)
        self.visual_encoder = VisualSequenceEncoder(in_channels=in_channels, d_model=d_model)
        self.token_prelude = TokenPrelude(
            vocab_size=vocab_size,
            max_text_len=max_text_len + 1,
            d_model=d_model,
            dropout=dropout,
        )
        self.layers = nn.ModuleList(
            [
                CrossAttnTransformerCore(
                    d_model=d_model,
                    n_heads=n_heads,
                    ffn_mult=ffn_mult,
                    dropout=dropout,
                    causal=True,
                )
                for _ in range(num_layers)
            ]
        )
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, vocab_size))

    def forward(self, image: torch.Tensor, target_tokens: torch.Tensor) -> torch.Tensor:
        """Teacher-forced causal forward pass.

        Prepends ``BOS_ID`` and shifts right to predict ``target_tokens`` ``[B, L]``.
        Output: logits ``[B, L, V]``.
        """
        b = image.shape[0]
        bos = torch.full(
            (b, 1), fill_value=DEFAULT_BOS_TOKEN_ID, dtype=torch.long, device=image.device
        )
        decoder_in = torch.cat([bos, target_tokens[:, :-1]], dim=1)  # [B, L]

        memory = self.visual_encoder(image)
        h = self.token_prelude(decoder_in)
        for layer in self.layers:
            h = h + layer(h, memory=memory)
        return self.head(h)

    @torch.no_grad()
    def decode_greedy(
        self,
        image: torch.Tensor,
        tokenizer: OCRTokenizer,
    ) -> tuple[torch.Tensor, list[str]]:
        """Autoregressive left-to-right greedy decoding."""
        b = image.shape[0]
        device = image.device
        memory = self.visual_encoder(image)

        generated = torch.full(
            (b, 1), fill_value=tokenizer.BOS_ID, dtype=torch.long, device=device
        )
        for _ in range(self.max_text_len):
            h = self.token_prelude(generated)
            for layer in self.layers:
                h = h + layer(h, memory=memory)
            next_logits = self.head(h[:, -1:, :]).float()  # [B, 1, V]
            next_logits[:, :, tokenizer.MASK_ID] = float("-inf")
            next_logits[:, :, tokenizer.BOS_ID] = float("-inf")
            next_tok = next_logits.argmax(dim=-1)  # [B, 1]
            generated = torch.cat([generated, next_tok], dim=1)

        pred_tokens = generated[:, 1:]  # drop BOS -> [B, L]
        texts = [tokenizer.decode(pred_tokens[i]) for i in range(b)]
        return pred_tokens, texts
