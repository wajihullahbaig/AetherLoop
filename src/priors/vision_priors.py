"""Frozen classical computer-vision priors: Gaussian/Laplacian pyramids, Sobel, and Hessian.

All filters are non-trainable (registered buffers only) and fully differentiable
with respect to their input tensor so gradients propagate cleanly through
iterative differentiable warping (``F.grid_sample``) in Phase 1/2 IGSL.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


def _to_luminance(x: torch.Tensor) -> torch.Tensor:
    """Convert an image tensor to single-channel luminance.

    Input:  ``[B, C, H, W]``
    Output: ``[B, 1, H, W]``
    """
    if x.ndim != 4:
        raise ValueError(f"Expected 4D tensor [B, C, H, W], got shape {tuple(x.shape)}.")
    channels = x.shape[1]
    if channels == 1:
        return x
    if channels == 3:
        # Rec. 601 luminance weights
        return (
            0.2989 * x[:, 0:1] + 0.5870 * x[:, 1:2] + 0.1140 * x[:, 2:3]
        )
    return x.mean(dim=1, keepdim=True)


def _pad_reflect_safe(x: torch.Tensor, pad: int) -> torch.Tensor:
    """Apply reflect padding, falling back to replicate when spatial dims are tiny."""
    _, _, h, w = x.shape
    mode = "reflect" if (h > pad and w > pad) else "replicate"
    return F.pad(x, (pad, pad, pad, pad), mode=mode)


class SobelFilter(nn.Module):
    """Fixed 3x3 Sobel edge filter returning ``[gx, gy, grad_magnitude]``.

    Input:  ``[B, C, H, W]``
    Output: ``[B, 3, H, W]``
    """

    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)

        kx = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
            dtype=torch.float32,
        ) / 8.0
        ky = kx.t().contiguous()
        # Shape: [2, 1, 3, 3]
        kernels = torch.stack([kx, ky], dim=0).unsqueeze(1)
        self.register_buffer("kernels", kernels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        lum = _to_luminance(x).float()
        padded = _pad_reflect_safe(lum, pad=1)
        grads = F.conv2d(padded, self.kernels.to(device=lum.device, dtype=torch.float32))
        gx = grads[:, 0:1]
        gy = grads[:, 1:2]
        mag = torch.sqrt(gx * gx + gy * gy + self.eps)
        return torch.cat([gx, gy, mag], dim=1).to(dtype=orig_dtype)


class HessianFilter(nn.Module):
    """Fixed 2nd-order spatial Hessian filter for curvature, blob, and corner cues.

    Computes second derivatives ``[I_xx, I_yy, I_xy]`` on lightly smoothed luminance,
    then derives ``trace = I_xx + I_yy`` and ``det = I_xx * I_yy - I_xy^2``.

    Input:  ``[B, C, H, W]``
    Output: ``[B, 2, H, W]`` (``[trace, det]``) or ``[B, 5, H, W]`` when
        ``include_components=True`` (``[I_xx, I_yy, I_xy, trace, det]``).
    """

    def __init__(self, include_components: bool = False) -> None:
        super().__init__()
        self.include_components = bool(include_components)

        # Light 3x3 binomial smoothing kernel before 2nd derivatives.
        smooth = torch.tensor(
            [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]],
            dtype=torch.float32,
        ) / 16.0
        self.register_buffer("smooth_kernel", smooth.view(1, 1, 3, 3))

        k_xx = torch.tensor(
            [[0.0, 0.0, 0.0], [1.0, -2.0, 1.0], [0.0, 0.0, 0.0]],
            dtype=torch.float32,
        )
        k_yy = k_xx.t().contiguous()
        k_xy = torch.tensor(
            [[1.0, 0.0, -1.0], [0.0, 0.0, 0.0], [-1.0, 0.0, 1.0]],
            dtype=torch.float32,
        ) / 4.0
        # Shape: [3, 1, 3, 3]
        hess_kernels = torch.stack([k_xx, k_yy, k_xy], dim=0).unsqueeze(1)
        self.register_buffer("hess_kernels", hess_kernels)

    @property
    def out_channels(self) -> int:
        return 5 if self.include_components else 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        lum = _to_luminance(x).float()

        smoothed = F.conv2d(
            _pad_reflect_safe(lum, pad=1),
            self.smooth_kernel.to(device=lum.device, dtype=torch.float32),
        )
        derivs = F.conv2d(
            _pad_reflect_safe(smoothed, pad=1),
            self.hess_kernels.to(device=lum.device, dtype=torch.float32),
        )
        ixx = derivs[:, 0:1]
        iyy = derivs[:, 1:2]
        ixy = derivs[:, 2:3]
        trace = ixx + iyy
        det = ixx * iyy - ixy * ixy

        if self.include_components:
            out = torch.cat([ixx, iyy, ixy, trace, det], dim=1)
        else:
            out = torch.cat([trace, det], dim=1)
        return out.to(dtype=orig_dtype)


@dataclass
class PyramidOutput:
    """Multi-scale Gaussian and Laplacian pyramid tensors.

    Attributes:
        gaussian: List ``[G_0, ..., G_{L-1}]`` from full resolution to coarsest.
        laplacian: List ``[L_0, ..., L_{L-2}, G_{L-1}]`` where ``L_i`` captures
            band-pass detail at level ``i`` and the final entry is the low-pass residual.
    """

    gaussian: list[torch.Tensor]
    laplacian: list[torch.Tensor]


class GaussianLaplacianPyramid(nn.Module):
    """Fixed Burt-Adelson 5x5 Gaussian and Laplacian image pyramid.

    Input:  ``[B, C, H, W]``
    Output: ``PyramidOutput`` (or stacked full-res tensor ``[B, C * num_levels, H, W]``
        via ``stacked_full_res``).
    """

    def __init__(self, num_levels: int = 3) -> None:
        super().__init__()
        if num_levels < 1:
            raise ValueError(f"num_levels must be >= 1, got {num_levels}.")
        self.num_levels = int(num_levels)

        k1d = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], dtype=torch.float32) / 16.0
        k2d = torch.outer(k1d, k1d)  # [5, 5]
        self.register_buffer("gauss_kernel", k2d.view(1, 1, 5, 5))

    def _gaussian_blur(self, x: torch.Tensor) -> torch.Tensor:
        channels = x.shape[1]
        kernel = self.gauss_kernel.to(device=x.device, dtype=x.dtype).expand(
            channels, 1, 5, 5
        )
        padded = _pad_reflect_safe(x, pad=2)
        return F.conv2d(padded, kernel, groups=channels)

    def _downsample(self, x: torch.Tensor) -> torch.Tensor:
        blurred = self._gaussian_blur(x)
        _, _, h, w = blurred.shape
        target_h = max(1, (h + 1) // 2)
        target_w = max(1, (w + 1) // 2)
        return F.interpolate(
            blurred, size=(target_h, target_w), mode="bilinear", align_corners=False
        )

    def _upsample(self, x: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
        up = F.interpolate(x, size=target_hw, mode="bilinear", align_corners=False)
        return self._gaussian_blur(up)

    def forward(self, x: torch.Tensor) -> PyramidOutput:
        if x.ndim != 4:
            raise ValueError(f"Expected 4D tensor [B, C, H, W], got shape {tuple(x.shape)}.")

        orig_dtype = x.dtype
        curr = x.float()
        gaussian_levels: list[torch.Tensor] = [curr]

        for _ in range(1, self.num_levels):
            curr = self._downsample(curr)
            gaussian_levels.append(curr)

        laplacian_levels: list[torch.Tensor] = []
        for idx in range(self.num_levels - 1):
            fine = gaussian_levels[idx]
            coarse = gaussian_levels[idx + 1]
            up_coarse = self._upsample(coarse, target_hw=(fine.shape[2], fine.shape[3]))
            laplacian_levels.append((fine - up_coarse).to(dtype=orig_dtype))
        laplacian_levels.append(gaussian_levels[-1].to(dtype=orig_dtype))

        gaussian_out = [g.to(dtype=orig_dtype) for g in gaussian_levels]
        return PyramidOutput(gaussian=gaussian_out, laplacian=laplacian_levels)

    def reconstruct(self, laplacian_levels: list[torch.Tensor]) -> torch.Tensor:
        """Reconstruct the full-resolution image from a Laplacian pyramid."""
        if not laplacian_levels:
            raise ValueError("laplacian_levels cannot be empty.")
        orig_dtype = laplacian_levels[0].dtype
        curr = laplacian_levels[-1].float()
        for detail in reversed(laplacian_levels[:-1]):
            up = self._upsample(curr, target_hw=(detail.shape[2], detail.shape[3]))
            curr = up + detail.float()
        return curr.to(dtype=orig_dtype)

    def stacked_full_res(self, x: torch.Tensor) -> torch.Tensor:
        """Compute Laplacian pyramid and upsample all bands to input ``(H, W)``.

        Input:  ``[B, C, H, W]``
        Output: ``[B, C * num_levels, H, W]``
        """
        pyramid = self.forward(x)
        target_hw = (x.shape[2], x.shape[3])
        aligned: list[torch.Tensor] = []
        for band in pyramid.laplacian:
            if (band.shape[2], band.shape[3]) != target_hw:
                band = F.interpolate(
                    band, size=target_hw, mode="bilinear", align_corners=False
                )
            aligned.append(band)
        return torch.cat(aligned, dim=1)


class VisionPriorExtractor(nn.Module):
    """Unified frozen classical vision prior bank for LoopedBlock input injection.

    Combines Sobel edge maps, Hessian curvature cues, and full-resolution
    Laplacian pyramid bands into a single ``[B, P, H, W]`` anchor tensor.

    Input:  ``[B, C, H, W]``
    Output: ``[B, out_channels, H, W]``
    """

    def __init__(
        self,
        num_pyramid_levels: int = 3,
        use_sobel: bool = True,
        use_hessian: bool = True,
        include_hessian_components: bool = False,
        pyramid_on_luminance: bool = True,
        input_channels: int = 3,
    ) -> None:
        super().__init__()
        if not (use_sobel or use_hessian or num_pyramid_levels > 0):
            raise ValueError("At least one classical vision prior must be enabled.")

        self.use_sobel = bool(use_sobel)
        self.use_hessian = bool(use_hessian)
        self.num_pyramid_levels = int(num_pyramid_levels)
        self.pyramid_on_luminance = bool(pyramid_on_luminance)
        self.input_channels = int(input_channels)

        self.sobel = SobelFilter() if self.use_sobel else None
        self.hessian = (
            HessianFilter(include_components=include_hessian_components)
            if self.use_hessian
            else None
        )
        self.pyramid = (
            GaussianLaplacianPyramid(num_levels=self.num_pyramid_levels)
            if self.num_pyramid_levels > 0
            else None
        )

    @property
    def out_channels(self) -> int:
        """Total number of prior channels produced for ``LoopedBlock(anchor_dim=...)``."""
        total = 0
        if self.sobel is not None:
            total += 3
        if self.hessian is not None:
            total += self.hessian.out_channels
        if self.pyramid is not None:
            pyr_ch = 1 if self.pyramid_on_luminance else self.input_channels
            total += pyr_ch * self.num_pyramid_levels
        return total

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features: list[torch.Tensor] = []
        if self.sobel is not None:
            features.append(self.sobel(x))
        if self.hessian is not None:
            features.append(self.hessian(x))
        if self.pyramid is not None:
            pyr_in = _to_luminance(x) if self.pyramid_on_luminance else x
            features.append(self.pyramid.stacked_full_res(pyr_in))
        return torch.cat(features, dim=1)
