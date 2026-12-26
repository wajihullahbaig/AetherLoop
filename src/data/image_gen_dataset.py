"""Phase 3: Full-color RGB image generation dataset pipeline and image-quality KPIs.

Supports open-source RGB datasets downloaded under ``data/image_gen/``:
  - ``cifar10`` (32x32 RGB, 10 classes)
  - ``flowers102`` (resized to 64x64 or 128x128 RGB, 102 classes)

Returns images normalized to ``[-1, 1]`` for Flow-Matching alongside class labels
and optional classical Sobel/Laplacian structure priors from ``src.priors``.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from src.priors import VisionPriorExtractor

ImageGenSource = Literal["cifar10", "flowers102"]

NUM_CLASSES_BY_SOURCE: dict[str, int] = {
    "cifar10": 10,
    "flowers102": 102,
}


def normalize_rgb(x_01: torch.Tensor) -> torch.Tensor:
    """Map RGB tensor from ``[0, 1]`` to ``[-1, 1]``."""
    return x_01 * 2.0 - 1.0


def denormalize_rgb(x_m11: torch.Tensor) -> torch.Tensor:
    """Map RGB tensor from ``[-1, 1]`` back to ``[0, 1]``."""
    return ((x_m11 + 1.0) * 0.5).clamp(0.0, 1.0)


def _load_rgb_torchvision_split(
    source: str,
    data_root: Path,
    split: Literal["train", "val"],
    split_override: str | None = None,
) -> Dataset[Any]:
    from torchvision import datasets

    key = source.strip().lower()
    if key not in NUM_CLASSES_BY_SOURCE:
        raise ValueError(
            f"Unsupported image_gen source '{source}'. Expected 'cifar10' or 'flowers102'."
        )

    dataset_dir = data_root / "image_gen" / key
    if not dataset_dir.exists():
        raise FileNotFoundError(
            f"Dataset '{key}' not found at {dataset_dir}. "
            f"Download it first with: python scripts/download_data.py --dataset {key}"
        )

    if key == "cifar10":
        return datasets.CIFAR10(root=str(dataset_dir), train=(split == "train"), download=False)
    resolved_split = split_override or ("train" if split == "train" else "val")
    if resolved_split not in ("train", "val", "test"):
        raise ValueError(f"Unsupported Flowers102 split '{resolved_split}'.")
    return datasets.Flowers102(
        root=str(dataset_dir),
        split=resolved_split,
        download=False,
    )


def _to_rgb_tensor_01(raw_img: Any, image_size: int) -> torch.Tensor:
    """Convert PIL image or tensor to float32 ``[3, image_size, image_size]`` in ``[0, 1]``."""
    if isinstance(raw_img, torch.Tensor):
        tensor = raw_img.float()
        if tensor.max().item() > 1.0:
            tensor = tensor / 255.0
    else:
        arr = np.asarray(raw_img.convert("RGB"), dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()

    if tensor.shape[0] == 1:
        tensor = tensor.repeat(3, 1, 1)
    if tensor.shape[1:] != (image_size, image_size):
        tensor = F.interpolate(
            tensor.unsqueeze(0),
            size=(image_size, image_size),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)
    return tensor.clamp(0.0, 1.0)


class RGBImageGenDataset(Dataset[dict[str, torch.Tensor]]):
    """RGB dataset for Phase 3 ``ImageLoop-DiT`` flow-matching training & evaluation.

    Each item returns:
      - ``image``: ``[3, H, W]`` float32 in ``[-1, 1]``
      - ``label``: scalar int64 class index
      - ``priors`` (when ``return_priors=True``): ``[P, H, W]`` frozen classical
        Sobel/Hessian/Laplacian conditioning tensor computed on ``[0, 1]`` RGB
    """

    def __init__(
        self,
        source: ImageGenSource = "cifar10",
        data_root: str | Path = "data",
        split: Literal["train", "val"] = "train",
        image_size: int = 32,
        max_samples: int | None = None,
        horizontal_flip: bool = True,
        return_priors: bool = False,
        num_pyramid_levels: int = 3,
        use_sobel: bool = True,
        use_hessian: bool = False,
        pyramid_on_luminance: bool = False,
        split_override: str | None = None,
        base_dataset: Dataset[Any] | None = None,
    ) -> None:
        self.source: ImageGenSource = source
        self.split = split
        self.image_size = int(image_size)
        self.horizontal_flip = bool(horizontal_flip) and (split == "train")
        self.return_priors = bool(return_priors)
        self.num_classes = NUM_CLASSES_BY_SOURCE.get(source, 10)

        self._base: Dataset[Any] = (
            base_dataset
            if base_dataset is not None
            else _load_rgb_torchvision_split(
                source=source,
                data_root=Path(data_root),
                split=split,
                split_override=split_override,
            )
        )
        total = len(self._base)  # type: ignore[arg-type]
        self.num_samples = min(int(max_samples), total) if max_samples is not None else total

        self.prior_extractor: VisionPriorExtractor | None = (
            VisionPriorExtractor(
                num_pyramid_levels=num_pyramid_levels,
                use_sobel=use_sobel,
                use_hessian=use_hessian,
                pyramid_on_luminance=pyramid_on_luminance,
                input_channels=3,
            )
            if self.return_priors
            else None
        )

    @property
    def prior_channels(self) -> int:
        return self.prior_extractor.out_channels if self.prior_extractor is not None else 0

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        split: Literal["train", "val"] = "train",
    ) -> RGBImageGenDataset:
        """Instantiate train or val ``RGBImageGenDataset`` from a resolved Phase 3 YAML config."""
        d_cfg = config.get("dataset", {})
        p_cfg = config.get("priors", {})
        data_root = Path(str(config.get("data", {}).get("root", "data")))
        max_samples_key = "train_samples" if split == "train" else "val_samples"
        raw_max = d_cfg.get(max_samples_key)
        split_override_key = "train_split" if split == "train" else "val_split"
        raw_split_override = d_cfg.get(split_override_key)
        return cls(
            source=d_cfg.get("source", "cifar10"),
            data_root=data_root,
            split=split,
            image_size=int(d_cfg.get("image_size", 32)),
            max_samples=int(raw_max) if raw_max is not None else None,
            horizontal_flip=bool(d_cfg.get("horizontal_flip", True)),
            return_priors=bool(p_cfg.get("enabled", False)),
            num_pyramid_levels=int(p_cfg.get("num_pyramid_levels", 3)),
            use_sobel=bool(p_cfg.get("use_sobel", True)),
            use_hessian=bool(p_cfg.get("use_hessian", False)),
            pyramid_on_luminance=bool(p_cfg.get("pyramid_on_luminance", False)),
            split_override=str(raw_split_override) if raw_split_override is not None else None,
        )

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if index < 0 or index >= self.num_samples:
            raise IndexError(f"Index {index} out of range for dataset of size {self.num_samples}.")

        raw_img, raw_label = self._base[index]
        img_01 = _to_rgb_tensor_01(raw_img, image_size=self.image_size)
        if self.horizontal_flip and torch.rand(1).item() < 0.5:
            img_01 = torch.flip(img_01, dims=[2])

        item: dict[str, torch.Tensor] = {
            "image": normalize_rgb(img_01),
            "label": torch.tensor(int(raw_label), dtype=torch.long),
        }
        if self.prior_extractor is not None:
            with torch.no_grad():
                item["priors"] = self.prior_extractor(img_01.unsqueeze(0)).squeeze(0)
        return item


def compute_color_channel_stats(
    generated_01: torch.Tensor,
    real_01: torch.Tensor,
) -> dict[str, float]:
    """Compare per-channel RGB mean and std between generated and real image batches.

    Input:
        generated_01: ``[B, 3, H, W]`` in ``[0, 1]``
        real_01:      ``[B', 3, H, W]`` in ``[0, 1]``
    Output:
        Dict with ``color_mean_l1`` and ``color_std_l1`` (lower is closer to real color stats).
    """
    gen = generated_01.detach().float()
    real = real_01.detach().float()
    gen_mean = gen.mean(dim=(0, 2, 3))
    real_mean = real.mean(dim=(0, 2, 3))
    gen_std = gen.std(dim=(0, 2, 3), unbiased=False)
    real_std = real.std(dim=(0, 2, 3), unbiased=False)
    return {
        "color_mean_l1": float((gen_mean - real_mean).abs().mean().item()),
        "color_std_l1": float((gen_std - real_std).abs().mean().item()),
    }


def compute_batch_ssim(
    x_01: torch.Tensor,
    y_01: torch.Tensor,
    window_size: int = 5,
    c1: float = 0.01**2,
    c2: float = 0.03**2,
) -> torch.Tensor:
    """Compute mean Structural Similarity (SSIM) between two ``[B, C, H, W]`` batches in ``[0, 1]``."""
    x = x_01.float()
    y = y_01.float()
    pad = window_size // 2
    mu_x = F.avg_pool2d(x, kernel_size=window_size, stride=1, padding=pad)
    mu_y = F.avg_pool2d(y, kernel_size=window_size, stride=1, padding=pad)

    mu_x_sq = mu_x * mu_x
    mu_y_sq = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x_sq = (F.avg_pool2d(x * x, window_size, 1, pad) - mu_x_sq).clamp(min=0.0)
    sigma_y_sq = (F.avg_pool2d(y * y, window_size, 1, pad) - mu_y_sq).clamp(min=0.0)
    sigma_xy = F.avg_pool2d(x * y, window_size, 1, pad) - mu_xy

    num = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    den = (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)
    return (num / den.clamp(min=1e-8)).mean()


def compute_feature_frechet_distance(
    real_feats: torch.Tensor,
    gen_feats: torch.Tensor,
    eps: float = 1e-6,
) -> float:
    """Compute Frechet Distance (FID proxy) between two ``[N, D]`` feature matrices.

    Uses symmetric eigendecomposition in ``float64`` for numerical stability
    with zero external SciPy requirement.
    """
    r = real_feats.detach().double()
    g = gen_feats.detach().double()
    if r.ndim != 2 or g.ndim != 2 or r.shape[1] != g.shape[1]:
        raise ValueError(
            f"Expected 2D [N, D] feature tensors with matching D, "
            f"got {tuple(r.shape)} and {tuple(g.shape)}."
        )

    mu_r = r.mean(dim=0)
    mu_g = g.mean(dim=0)
    diff = mu_r - mu_g

    r_centered = r - mu_r
    g_centered = g - mu_g
    denom_r = max(r.shape[0] - 1, 1)
    denom_g = max(g.shape[0] - 1, 1)
    eye = torch.eye(r.shape[1], dtype=torch.float64, device=r.device) * eps
    cov_r = (r_centered.T @ r_centered) / denom_r + eye
    cov_g = (g_centered.T @ g_centered) / denom_g + eye

    # Symmetric matrix square root of cov_r: cov_r^(1/2)
    eigvals_r, eigvecs_r = torch.linalg.eigh(cov_r)
    sqrt_r = eigvecs_r @ torch.diag(eigvals_r.clamp(min=0.0).sqrt()) @ eigvecs_r.T

    # Trace of sqrt(cov_r @ cov_g) == Trace of sqrt(sqrt_r @ cov_g @ sqrt_r)
    prod = sqrt_r @ cov_g @ sqrt_r
    prod = 0.5 * (prod + prod.T)
    eigvals_p = torch.linalg.eigvalsh(prod).clamp(min=0.0)
    trace_covmean = eigvals_p.sqrt().sum()

    fid = diff.dot(diff) + torch.trace(cov_r) + torch.trace(cov_g) - 2.0 * trace_covmean
    return float(max(0.0, fid.item()))
