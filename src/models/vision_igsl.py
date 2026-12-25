"""Phase 1: Iterative Geometric-Semantic Loop (IGSL) with differentiable F.grid_sample warping.

Reuses ``src.core.LoopedBlock`` and ``src.priors.VisionPriorExtractor`` to iteratively
refine a dense 2D displacement field across ``T`` weight-tied recurrent passes,
re-sampling classical Sobel/Hessian/Laplacian priors on the progressively straightened
image and feeding back the current warp estimate at every loop step.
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
from src.priors import VisionPriorExtractor


def make_identity_grid(
    batch_size: int,
    height: int,
    width: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Create a normalized ``[-1, 1]`` sampling grid for ``F.grid_sample``.

    Output: ``[B, H, W, 2]`` in ``(x, y)`` order (matching ``F.grid_sample``).
    """
    ys = torch.linspace(-1.0, 1.0, steps=height, device=device, dtype=dtype)
    xs = torch.linspace(-1.0, 1.0, steps=width, device=device, dtype=dtype)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    base = torch.stack([grid_x, grid_y], dim=-1)  # [H, W, 2]
    return base.unsqueeze(0).expand(batch_size, height, width, 2).contiguous()


def make_coord_channels(
    batch_size: int,
    height: int,
    width: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Create normalized ``(x, y)`` CoordConv channels in ``[-1, 1]``.

    Output: ``[B, 2, H, W]``
    """
    grid = make_identity_grid(batch_size, height, width, device=device, dtype=dtype)
    return grid.permute(0, 3, 1, 2).contiguous()


def warp_image(
    image: torch.Tensor,
    flow: torch.Tensor,
    padding_mode: str = "border",
) -> torch.Tensor:
    """Differentiably warp ``image`` using a normalized displacement field ``flow``.

    Computes ``grid_sample`` in ``float32`` to prevent ``bfloat16`` coordinate
    quantization, then casts back to ``image.dtype``.

    Input:
        image: ``[B, C, H, W]``
        flow:  ``[B, 2, H, W]`` normalized ``(dx, dy)`` offsets in ``[-1, 1]`` units
    Output:
        warped: ``[B, C, H, W]``
    """
    if image.ndim != 4 or flow.ndim != 4:
        raise ValueError(
            f"Expected 4D tensors, got image={tuple(image.shape)}, flow={tuple(flow.shape)}."
        )
    if flow.shape[1] != 2 or flow.shape[0] != image.shape[0] or flow.shape[2:] != image.shape[2:]:
        raise ValueError(
            f"Flow shape {tuple(flow.shape)} incompatible with image shape {tuple(image.shape)}."
        )

    orig_dtype = image.dtype
    b, _, h, w = image.shape
    identity = make_identity_grid(b, h, w, device=image.device, dtype=torch.float32)
    sampling_grid = identity + flow.float().permute(0, 2, 3, 1)

    warped = F.grid_sample(
        image.float(),
        sampling_grid,
        mode="bilinear",
        padding_mode=padding_mode,
        align_corners=True,
    )
    return warped.to(dtype=orig_dtype)


class MultiScaleConvCore(nn.Module):
    """Weight-tied spatial core combining local 3x3, dilated 3x3, and global context pooling.

    Input:  ``[B, C, H, W]``
    Output: ``[B, C, H, W]``
    """

    def __init__(
        self,
        channels: int,
        num_groups: int = 8,
        dilation: int = 2,
    ) -> None:
        super().__init__()
        groups = min(num_groups, channels)
        while channels % groups != 0 and groups > 1:
            groups -= 1

        self.norm1 = nn.GroupNorm(groups, channels)
        self.local_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.dilated_conv = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=dilation,
            dilation=dilation,
        )
        # Global context branch (lightweight image-wide geometric summary)
        self.global_proj = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=1),
        )
        self.act = nn.GELU()
        self.norm2 = nn.GroupNorm(groups, channels)
        self.fuse_conv = nn.Conv2d(channels * 2, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        local_feat = self.act(self.local_conv(h))
        context_feat = self.act(self.dilated_conv(h))
        merged = torch.cat([local_feat, context_feat], dim=1)
        out = self.fuse_conv(merged) + self.global_proj(h)
        return self.norm2(out)


class WarpHead(nn.Module):
    """Coda head mapping latent features to a bounded 2D normalized displacement field.

    Small-variance initialization keeps initial predictions near identity while
    ensuring non-zero gradients flow into the recurrent core from step 1.

    Input:  ``[B, hidden_channels, H, W]``
    Output: ``[B, 2, H, W]`` bounded in ``[-max_displacement, max_displacement]``
    """

    def __init__(
        self,
        hidden_channels: int,
        max_displacement: float = 0.5,
        num_groups: int = 8,
    ) -> None:
        super().__init__()
        if max_displacement <= 0.0:
            raise ValueError(f"max_displacement must be positive, got {max_displacement}.")
        self.max_displacement = float(max_displacement)

        groups = min(num_groups, hidden_channels)
        while hidden_channels % groups != 0 and groups > 1:
            groups -= 1

        self.net = nn.Sequential(
            nn.GroupNorm(groups, hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels // 2, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.out_proj = nn.Conv2d(hidden_channels // 2, 2, kernel_size=1)
        nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        raw = self.out_proj(self.net(h))
        return self.max_displacement * torch.tanh(raw)


@dataclass
class IGSLOutput:
    """Outputs produced by ``VisionIGSL.forward``.

    Attributes:
        final_flow: Final predicted displacement field ``[B, 2, H, W]``.
        final_warped: Input image warped by ``final_flow`` ``[B, C, H, W]``.
        loop_flows: Per-loop displacement fields ``[flow_1, ..., flow_T]`` when
            ``return_all_outputs=True``, or ``[final_flow]`` otherwise.
        loop_warped: Per-loop warped images ``[warped_1, ..., warped_T]`` when
            ``return_all_outputs=True``, or ``[final_warped]`` otherwise.
        hidden_states: Intermediate latent states ``[h_1, ..., h_T]`` when requested.
    """

    final_flow: torch.Tensor
    final_warped: torch.Tensor
    loop_flows: list[torch.Tensor]
    loop_warped: list[torch.Tensor]
    hidden_states: list[torch.Tensor]


class VisionIGSL(nn.Module):
    """Iterative Geometric-Semantic Loop (IGSL) for Phase 1 Vision geometry refinement.

    Uses CoordConv ``(x, y)`` channels, frozen classical Sobel/Hessian/Laplacian priors,
    and iterative warp-feedback injection across ``T`` weight-tied passes of ``LoopedBlock``.

    Input:  ``x: [B, C, H, W]`` (distorted/warped input image)
    Output: ``IGSLOutput`` with per-loop warp fields ``[B, 2, H, W]`` and
            straightened images ``[B, C, H, W]``.
    """

    def __init__(
        self,
        in_channels: int = 3,
        hidden_channels: int = 64,
        default_num_loops: int = 4,
        num_pyramid_levels: int = 3,
        use_sobel: bool = True,
        use_hessian: bool = True,
        include_hessian_components: bool = False,
        pyramid_on_luminance: bool = True,
        injection_mode: InjectionMode = "concat",
        gate_mode: GateMode = "residual",
        gate_bias_init: float = 0.0,
        max_displacement: float = 0.5,
        core_dilation: int = 2,
        num_groups: int = 8,
        use_iterative_rewarp: bool = True,
        gradient_checkpointing: bool = False,
        check_finite: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.hidden_channels = int(hidden_channels)
        self.use_iterative_rewarp = bool(use_iterative_rewarp)

        self.prior_extractor = VisionPriorExtractor(
            num_pyramid_levels=num_pyramid_levels,
            use_sobel=use_sobel,
            use_hessian=use_hessian,
            include_hessian_components=include_hessian_components,
            pyramid_on_luminance=pyramid_on_luminance,
            input_channels=in_channels,
        )

        groups = min(num_groups, hidden_channels)
        while hidden_channels % groups != 0 and groups > 1:
            groups -= 1

        # CoordConv prelude: receives [image (C) + (x, y) coords (2)]
        prelude = nn.Sequential(
            nn.Conv2d(in_channels + 2, hidden_channels, kernel_size=3, padding=1),
            nn.GroupNorm(groups, hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
        )
        core = MultiScaleConvCore(
            channels=hidden_channels,
            num_groups=groups,
            dilation=core_dilation,
        )
        coda = WarpHead(
            hidden_channels=hidden_channels,
            max_displacement=max_displacement,
            num_groups=groups,
        )

        # Anchor combines classical priors (P) + current flow estimate (2) + coords (2).
        anchor_channels = self.prior_extractor.out_channels + 4

        self.loop_engine = LoopedBlock(
            prelude=prelude,
            core=core,
            coda=coda,
            hidden_dim=hidden_channels,
            default_num_loops=default_num_loops,
            channel_dim=1,
            anchor_dim=anchor_channels,
            injection_mode=injection_mode,
            inject_prelude=False,
            gate_mode=gate_mode,
            gate_bias_init=gate_bias_init,
            gradient_checkpointing=gradient_checkpointing,
            check_finite=check_finite,
        )

    @property
    def core(self) -> nn.Module:
        """Expose the weight-tied recurrent core for core gradient-norm tracking."""
        return self.loop_engine.core

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> VisionIGSL:
        """Instantiate ``VisionIGSL`` from a resolved YAML configuration mapping."""
        p_cfg = config.get("priors", {})
        m_cfg = config.get("model", {})
        n_cfg = config.get("numerics", {})
        return cls(
            in_channels=int(m_cfg.get("in_channels", 3)),
            hidden_channels=int(m_cfg.get("hidden_channels", 64)),
            default_num_loops=int(m_cfg.get("num_loops", 4)),
            num_pyramid_levels=int(p_cfg.get("num_pyramid_levels", 3)),
            use_sobel=bool(p_cfg.get("use_sobel", True)),
            use_hessian=bool(p_cfg.get("use_hessian", True)),
            include_hessian_components=bool(p_cfg.get("include_hessian_components", False)),
            pyramid_on_luminance=bool(p_cfg.get("pyramid_on_luminance", True)),
            injection_mode=m_cfg.get("injection_mode", "concat"),
            gate_mode=m_cfg.get("gate_mode", "residual"),
            gate_bias_init=float(m_cfg.get("gate_bias_init", 0.0)),
            max_displacement=float(m_cfg.get("max_displacement", 0.5)),
            core_dilation=int(m_cfg.get("core_dilation", 2)),
            num_groups=int(m_cfg.get("num_groups", 8)),
            use_iterative_rewarp=bool(m_cfg.get("use_iterative_rewarp", True)),
            gradient_checkpointing=bool(m_cfg.get("gradient_checkpointing", False)),
            check_finite=bool(n_cfg.get("check_finite_activations", False)),
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        num_loops: int | None = None,
        return_all_outputs: bool = False,
        return_hidden_states: bool = False,
    ) -> IGSLOutput:
        """Run ``T`` iterative geometric-semantic refinement passes on ``x``."""
        b, _, h, w = x.shape
        coords = make_coord_channels(b, h, w, device=x.device, dtype=x.dtype)
        prelude_in = torch.cat([x, coords], dim=1)

        initial_priors = self.prior_extractor(x)
        zero_flow = torch.zeros((b, 2, h, w), device=x.device, dtype=x.dtype)

        if self.use_iterative_rewarp:
            def _iterative_prior_anchor(h_prev: torch.Tensor, step_idx: int) -> torch.Tensor:
                if step_idx == 1:
                    return torch.cat([initial_priors, zero_flow, coords], dim=1)
                flow_est = self.loop_engine.coda(h_prev)
                warped_x = warp_image(x, flow_est)
                warped_priors = self.prior_extractor(warped_x)
                return torch.cat([warped_priors, flow_est, coords], dim=1)

            looped = self.loop_engine(
                prelude_in,
                num_loops=num_loops,
                anchor_fn=_iterative_prior_anchor,
                return_all_outputs=return_all_outputs,
                return_hidden_states=return_hidden_states,
            )
        else:
            static_anchor = torch.cat([initial_priors, zero_flow, coords], dim=1)
            looped = self.loop_engine(
                prelude_in,
                num_loops=num_loops,
                anchor=static_anchor,
                return_all_outputs=return_all_outputs,
                return_hidden_states=return_hidden_states,
            )

        loop_flows = looped.loop_outputs
        loop_warped = [warp_image(x, flow) for flow in loop_flows]
        return IGSLOutput(
            final_flow=loop_flows[-1],
            final_warped=loop_warped[-1],
            loop_flows=loop_flows,
            loop_warped=loop_warped,
            hidden_states=looped.hidden_states,
        )
