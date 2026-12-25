"""Phase 1 synthetic warped geometric dataset with exact ground-truth deformation fields.

Generates crisp procedural RGB geometric scenes (coordinate grids, nested rectangles,
circles, checkerboards, and crosses) paired with exact projective homography and/or
smooth diffeomorphic thin-plate-spline (TPS / RBF) warps such that:

    warp_image(warped_image, gt_flow) ~= clean_image
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from src.models.vision_igsl import make_identity_grid, warp_image

WarpType = Literal["homography", "tps", "both"]


def _solve_homography_from_corners(
    src_corners: torch.Tensor,
    dst_corners: torch.Tensor,
) -> torch.Tensor:
    """Solve the exact 3x3 projective homography ``H`` mapping ``src_corners -> dst_corners``.

    Input:
        src_corners: ``[4, 2]`` in ``(x, y)`` coordinates
        dst_corners: ``[4, 2]`` in ``(x, y)`` coordinates
    Output:
        H: ``[3, 3]`` float32 homography matrix with ``H[2, 2] == 1``
    """
    rows: list[torch.Tensor] = []
    rhs: list[torch.Tensor] = []
    for i in range(4):
        x, y = src_corners[i, 0], src_corners[i, 1]
        u, v = dst_corners[i, 0], dst_corners[i, 1]
        rows.append(torch.stack([x, y, torch.ones_like(x), torch.zeros_like(x), torch.zeros_like(x), torch.zeros_like(x), -u * x, -u * y]))
        rhs.append(u)
        rows.append(torch.stack([torch.zeros_like(x), torch.zeros_like(x), torch.zeros_like(x), x, y, torch.ones_like(x), -v * x, -v * y]))
        rhs.append(v)

    a_mat = torch.stack(rows, dim=0)  # [8, 8]
    b_vec = torch.stack(rhs, dim=0).unsqueeze(-1)  # [8, 1]
    h_vals = torch.linalg.solve(a_mat, b_vec).squeeze(-1)  # [8]
    return torch.cat([h_vals, torch.ones(1, dtype=h_vals.dtype)]).view(3, 3)


def _apply_homography_to_grid(h_mat: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """Apply a 3x3 homography to a ``[H, W, 2]`` coordinate grid.

    Input:
        h_mat: ``[3, 3]``
        grid:  ``[H, W, 2]``
    Output:
        warped_grid: ``[H, W, 2]``
    """
    h, w, _ = grid.shape
    ones = torch.ones((h, w, 1), dtype=grid.dtype, device=grid.device)
    homog = torch.cat([grid, ones], dim=-1)  # [H, W, 3]
    mapped = torch.einsum("ij,hwj->hwi", h_mat, homog)
    denom = mapped[..., 2:3].clamp(min=1e-6)
    return mapped[..., :2] / denom


def sample_homography_flows(
    height: int,
    width: int,
    max_corner_offset: float,
    rng: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample an exact invertible homography returning ``(fwd_grid, gt_unwarp_flow)``.

    ``fwd_grid`` maps warped pixels -> clean source coordinates (used to synthesize
    ``warped_image`` via ``F.grid_sample(clean, fwd_grid)``).
    ``gt_unwarp_flow`` maps clean pixels -> warped offsets so that
    ``warp_image(warped_image, gt_unwarp_flow) ~= clean_image``.

    Output:
        fwd_grid:       ``[1, H, W, 2]``
        gt_unwarp_flow: ``[2, H, W]``
    """
    base_grid = make_identity_grid(1, height, width, device=torch.device("cpu"))[0]  # [H, W, 2]
    canonical_corners = torch.tensor(
        [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]],
        dtype=torch.float32,
    )
    offset = (torch.rand((4, 2), generator=rng) * 2.0 - 1.0) * float(max_corner_offset)
    warped_corners = canonical_corners + offset

    # H maps clean -> warped; H_inv maps warped -> clean.
    h_clean_to_warped = _solve_homography_from_corners(canonical_corners, warped_corners)
    h_warped_to_clean = torch.linalg.inv(h_clean_to_warped)

    inv_grid = _apply_homography_to_grid(h_clean_to_warped, base_grid)  # clean -> warped
    fwd_grid = _apply_homography_to_grid(h_warped_to_clean, base_grid)  # warped -> clean

    gt_unwarp_flow = (inv_grid - base_grid).permute(2, 0, 1).contiguous()  # [2, H, W]
    return fwd_grid.unsqueeze(0), gt_unwarp_flow


def _eval_tps_displacement(
    coords: torch.Tensor,
    centers: torch.Tensor,
    weights: torch.Tensor,
    sigma: float,
) -> torch.Tensor:
    """Evaluate a smooth radial-basis (Gaussian-regularized TPS) displacement field.

    Input:
        coords:  ``[H, W, 2]``
        centers: ``[K, 2]``
        weights: ``[K, 2]``
    Output:
        disp:    ``[H, W, 2]``
    """
    diff = coords.unsqueeze(-2) - centers.view(1, 1, -1, 2)  # [H, W, K, 2]
    dist_sq = (diff * diff).sum(dim=-1)  # [H, W, K]
    basis = torch.exp(-dist_sq / (2.0 * sigma * sigma))  # [H, W, K]
    return torch.einsum("hwk,kd->hwd", basis, weights)


def sample_tps_flows(
    height: int,
    width: int,
    max_displacement: float,
    rng: torch.Generator,
    num_control_points: int = 9,
    sigma: float = 0.65,
    num_inv_iters: int = 12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a smooth diffeomorphic TPS/RBF warp and its accurate fixed-point inverse.

    Output:
        fwd_grid:       ``[1, H, W, 2]`` (warped -> clean)
        gt_unwarp_flow: ``[2, H, W]``    (clean -> warped offset)
    """
    base_grid = make_identity_grid(1, height, width, device=torch.device("cpu"))[0]  # [H, W, 2]
    side = max(2, int(round(math.sqrt(num_control_points))))
    lin = torch.linspace(-0.75, 0.75, steps=side)
    gy, gx = torch.meshgrid(lin, lin, indexing="ij")
    centers = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)  # [K, 2]

    # Scale per-control-point weights gently so the displacement stays diffeomorphic.
    raw_weights = (torch.rand((centers.shape[0], 2), generator=rng) * 2.0 - 1.0)
    raw_weights = raw_weights * (float(max_displacement) / max(1.5, math.sqrt(centers.shape[0])))

    disp_clean_to_warped = _eval_tps_displacement(base_grid, centers, raw_weights, sigma=sigma)
    max_norm = disp_clean_to_warped.abs().max().item()
    if max_norm > max_displacement and max_norm > 1e-6:
        scale = float(max_displacement) / max_norm
        raw_weights = raw_weights * scale
        disp_clean_to_warped = disp_clean_to_warped * scale

    # Invert phi(q) = q + u(q) = p via fixed-point iteration q_{k+1} = p - u(q_k).
    q = base_grid.clone()
    for _ in range(num_inv_iters):
        q = base_grid - _eval_tps_displacement(q, centers, raw_weights, sigma=sigma)

    fwd_grid = q.unsqueeze(0)  # [1, H, W, 2]
    gt_unwarp_flow = disp_clean_to_warped.permute(2, 0, 1).contiguous()  # [2, H, W]
    return fwd_grid, gt_unwarp_flow


def generate_geometric_scene(
    height: int,
    width: int,
    rng: torch.Generator,
    in_channels: int = 3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Procedurally render a clean geometric scene (grid + shapes) and foreground mask.

    Output:
        image: ``[C, H, W]`` in ``[0, 1]``
        mask:  ``[1, H, W]`` binary foreground mask in ``{0.0, 1.0}``
    """
    ys = torch.linspace(-1.0, 1.0, steps=height)
    xs = torch.linspace(-1.0, 1.0, steps=width)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")  # [H, W]

    # Subtle background gradient so spatial priors are non-trivial everywhere.
    bg_color = 0.08 + 0.12 * torch.rand((3, 1, 1), generator=rng)
    grad_dir = 0.05 * (xx + yy).unsqueeze(0)
    img = (bg_color + grad_dir).clamp(0.0, 1.0).repeat(1, 1, 1)
    if img.shape[1:] != (height, width):
        img = bg_color.expand(3, height, width) + grad_dir

    mask = torch.zeros((1, height, width), dtype=torch.float32)

    # 1) Canonical outer border frame (clear document/page boundary cue).
    outer_frame = ((xx.abs() <= 0.86) & (yy.abs() <= 0.86)) & ~(
        (xx.abs() <= 0.78) & (yy.abs() <= 0.78)
    )
    frame_color = 0.65 + 0.30 * torch.rand((3, 1, 1), generator=rng)
    img = torch.where(outer_frame.unsqueeze(0), frame_color.expand_as(img), img)
    mask = torch.maximum(mask, outer_frame.float().unsqueeze(0))

    # 2) Regular canonical coordinate grid inside the frame.
    grid_freq = int(torch.randint(4, 7, (1,), generator=rng).item())
    line_thickness = 0.085
    grid_x = torch.abs(torch.sin(math.pi * grid_freq * xx * 0.5)) < line_thickness
    grid_y = torch.abs(torch.sin(math.pi * grid_freq * yy * 0.5)) < line_thickness
    grid_mask = (grid_x | grid_y) & (xx.abs() < 0.78) & (yy.abs() < 0.78)
    grid_color = 0.45 + 0.40 * torch.rand((3, 1, 1), generator=rng)
    img = torch.where(grid_mask.unsqueeze(0), grid_color.expand_as(img), img)
    mask = torch.maximum(mask, grid_mask.float().unsqueeze(0))

    # 3) Centered nested rectangle ring (unambiguous canonical symmetry & corners).
    rw = 0.44
    rh = 0.44
    outer_rect = (xx.abs() <= rw) & (yy.abs() <= rh)
    inner_rect = (xx.abs() <= rw - 0.08) & (yy.abs() <= rh - 0.08)
    rect_ring = outer_rect & (~inner_rect)
    rect_color = 0.45 + 0.50 * torch.rand((3, 1, 1), generator=rng)
    img = torch.where(rect_ring.unsqueeze(0), rect_color.expand_as(img), img)
    mask = torch.maximum(mask, outer_rect.float().unsqueeze(0))

    # 4) Centered concentric circle + crosshair fiducial marker.
    circle = (xx * xx + yy * yy) <= (0.20 * 0.20)
    circle_color = 0.40 + 0.55 * torch.rand((3, 1, 1), generator=rng)
    img = torch.where(circle.unsqueeze(0), circle_color.expand_as(img), img)
    mask = torch.maximum(mask, circle.float().unsqueeze(0))

    cross = ((xx.abs() < 0.03) & (yy.abs() < 0.30)) | ((yy.abs() < 0.03) & (xx.abs() < 0.30))
    img = torch.where(cross.unsqueeze(0), torch.ones_like(img) * 0.95, img)
    mask = torch.maximum(mask, cross.float().unsqueeze(0))

    img = img.clamp(0.0, 1.0)
    if in_channels == 1:
        img = (0.2989 * img[0:1] + 0.5870 * img[1:2] + 0.1140 * img[2:3]).clamp(0.0, 1.0)
    elif in_channels != 3:
        raise ValueError(f"Unsupported in_channels={in_channels}; expected 1 or 3.")

    return img.contiguous(), mask.contiguous()


class SyntheticWarpDataset(Dataset[dict[str, torch.Tensor]]):
    """Deterministic on-the-fly dataset of warped geometric shapes & grids.

    Each item is a dictionary containing:
      - ``warped_image``: ``[C, H, W]`` distorted input image in ``[0, 1]``
      - ``clean_image``:  ``[C, H, W]`` canonical unwarped target image in ``[0, 1]``
      - ``gt_flow``:      ``[2, H, W]`` exact normalized unwarping displacement field
      - ``clean_mask``:   ``[1, H, W]`` canonical foreground mask in ``{0, 1}``
      - ``warped_mask``:  ``[1, H, W]`` warped foreground mask for IoU evaluation
    """

    def __init__(
        self,
        num_samples: int = 2000,
        image_size: int = 64,
        in_channels: int = 3,
        warp_type: WarpType = "both",
        max_displacement: float = 0.25,
        noise_std: float = 0.015,
        seed: int = 42,
        cache_in_memory: bool = False,
    ) -> None:
        if num_samples < 1:
            raise ValueError(f"num_samples must be >= 1, got {num_samples}.")
        if image_size < 16:
            raise ValueError(f"image_size must be >= 16, got {image_size}.")
        if warp_type not in ("homography", "tps", "both"):
            raise ValueError(
                f"Unsupported warp_type '{warp_type}'. Expected 'homography', 'tps', or 'both'."
            )

        self.num_samples = int(num_samples)
        self.image_size = int(image_size)
        self.in_channels = int(in_channels)
        self.warp_type: WarpType = warp_type
        self.max_displacement = float(max_displacement)
        self.noise_std = float(noise_std)
        self.seed = int(seed)
        self.cache_in_memory = bool(cache_in_memory)
        self._cache: list[dict[str, torch.Tensor]] | None = None
        if self.cache_in_memory:
            self._cache = [self._generate_item(idx) for idx in range(self.num_samples)]

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        split: Literal["train", "val"] = "train",
    ) -> SyntheticWarpDataset:
        """Build a train or val ``SyntheticWarpDataset`` from a resolved YAML config."""
        d_cfg = config.get("dataset", {})
        m_cfg = config.get("model", {})
        base_seed = int(config.get("reproducibility", {}).get("seed", 42))

        num_samples = int(
            d_cfg.get("train_samples", 2000)
            if split == "train"
            else d_cfg.get("val_samples", 400)
        )
        split_seed = base_seed if split == "train" else base_seed + 100_000
        return cls(
            num_samples=num_samples,
            image_size=int(d_cfg.get("image_size", 64)),
            in_channels=int(m_cfg.get("in_channels", 3)),
            warp_type=d_cfg.get("warp_type", "both"),
            max_displacement=float(d_cfg.get("max_displacement", 0.25)),
            noise_std=float(d_cfg.get("noise_std", 0.015)),
            seed=split_seed,
            cache_in_memory=bool(d_cfg.get("cache_in_memory", False)),
        )

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if index < 0 or index >= self.num_samples:
            raise IndexError(f"Index {index} out of range for dataset of size {self.num_samples}.")
        if self._cache is not None:
            return self._cache[index]
        return self._generate_item(index)

    def _generate_item(self, index: int) -> dict[str, torch.Tensor]:

        rng = torch.Generator()
        rng.manual_seed(self.seed + index * 9973)

        clean_img, clean_mask = generate_geometric_scene(
            height=self.image_size,
            width=self.image_size,
            rng=rng,
            in_channels=self.in_channels,
        )

        if self.warp_type == "both":
            use_homography = bool(torch.randint(0, 2, (1,), generator=rng).item() == 0)
        else:
            use_homography = self.warp_type == "homography"

        if use_homography:
            fwd_grid, gt_flow = sample_homography_flows(
                height=self.image_size,
                width=self.image_size,
                max_corner_offset=self.max_displacement,
                rng=rng,
            )
        else:
            fwd_grid, gt_flow = sample_tps_flows(
                height=self.image_size,
                width=self.image_size,
                max_displacement=self.max_displacement,
                rng=rng,
            )

        warped_img = F.grid_sample(
            clean_img.unsqueeze(0),
            fwd_grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        ).squeeze(0)

        warped_mask = F.grid_sample(
            clean_mask.unsqueeze(0),
            fwd_grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        ).squeeze(0)
        warped_mask = (warped_mask >= 0.5).float()

        if self.noise_std > 0.0:
            noise = torch.randn(warped_img.shape, generator=rng) * self.noise_std
            warped_img = (warped_img + noise).clamp(0.0, 1.0)

        return {
            "warped_image": warped_img,
            "clean_image": clean_img,
            "gt_flow": gt_flow,
            "clean_mask": clean_mask,
            "warped_mask": warped_mask,
        }


def compute_warp_epe(pred_flow: torch.Tensor, gt_flow: torch.Tensor) -> torch.Tensor:
    """Compute mean End-Point Error (Euclidean norm) between predicted and GT flows.

    Input:
        pred_flow: ``[B, 2, H, W]``
        gt_flow:   ``[B, 2, H, W]``
    Output:
        scalar tensor (mean EPE in normalized coordinate units)
    """
    diff = pred_flow - gt_flow
    return torch.sqrt((diff * diff).sum(dim=1) + 1e-8).mean()


def compute_warped_mask_iou(
    warped_mask: torch.Tensor,
    pred_flow: torch.Tensor,
    clean_mask: torch.Tensor,
) -> torch.Tensor:
    """Unwarp ``warped_mask`` with ``pred_flow`` and compute binary IoU against ``clean_mask``.

    Input:
        warped_mask: ``[B, 1, H, W]``
        pred_flow:   ``[B, 2, H, W]``
        clean_mask:  ``[B, 1, H, W]``
    Output:
        scalar tensor in ``[0, 1]``
    """
    unwarped = warp_image(warped_mask, pred_flow, padding_mode="zeros")
    pred_bin = unwarped >= 0.5
    gt_bin = clean_mask >= 0.5
    intersection = (pred_bin & gt_bin).float().sum(dim=(1, 2, 3))
    union = (pred_bin | gt_bin).float().sum(dim=(1, 2, 3)).clamp(min=1.0)
    return (intersection / union).mean()
