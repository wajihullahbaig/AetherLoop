"""Real open-source image wrapper applying exact homography & TPS warps for Phase 1 IGSL.

Wraps downloaded torchvision datasets (``cifar10``, ``fashion_mnist``, ``mnist``)
stored under ``data/<modality>/<dataset>/``, embeds each real image inside a
canonical framed viewport so single-image dewarping is well-posed, and applies
exact ground-truth homography / TPS deformation fields.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from src.data.synthetic_warps import (
    WarpType,
    sample_homography_flows,
    sample_tps_flows,
)

RealDatasetName = Literal["cifar10", "fashion_mnist", "mnist"]

_MODALITY_BY_DATASET: dict[str, str] = {
    "cifar10": "image_gen",
    "fashion_mnist": "vision",
    "mnist": "vision",
}


def _load_torchvision_split(
    dataset_name: str,
    data_root: Path,
    train: bool,
) -> Dataset[Any]:
    """Load a previously downloaded torchvision dataset without triggering network calls."""
    from torchvision import datasets

    key = dataset_name.strip().lower()
    if key not in _MODALITY_BY_DATASET:
        raise ValueError(
            f"Unsupported real dataset '{dataset_name}'. "
            f"Expected one of: {', '.join(sorted(_MODALITY_BY_DATASET))}."
        )

    dataset_dir = data_root / _MODALITY_BY_DATASET[key] / key
    if not dataset_dir.exists():
        raise FileNotFoundError(
            f"Dataset '{key}' not found at {dataset_dir}. "
            f"Download it first with: python scripts/download_data.py --dataset {key}"
        )

    if key == "cifar10":
        return datasets.CIFAR10(root=str(dataset_dir), train=train, download=False)
    if key == "fashion_mnist":
        return datasets.FashionMNIST(root=str(dataset_dir), train=train, download=False)
    return datasets.MNIST(root=str(dataset_dir), train=train, download=False)


def _pil_to_tensor_chw(pil_img: Any, in_channels: int) -> torch.Tensor:
    """Convert a PIL image to a float32 tensor ``[C, H, W]`` in ``[0, 1]``."""
    arr = np.asarray(pil_img, dtype=np.float32) / 255.0
    if arr.ndim == 2:
        tensor = torch.from_numpy(arr).unsqueeze(0)  # [1, H, W]
    else:
        tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()  # [C, H, W]

    if in_channels == 3 and tensor.shape[0] == 1:
        tensor = tensor.repeat(3, 1, 1)
    elif in_channels == 1 and tensor.shape[0] == 3:
        tensor = 0.2989 * tensor[0:1] + 0.5870 * tensor[1:2] + 0.1140 * tensor[2:3]
    return tensor.clamp(0.0, 1.0)


class RealImageWarpDataset(Dataset[dict[str, torch.Tensor]]):
    """Applies exact homography/TPS warps to real open-source images (CIFAR-10 / Fashion-MNIST / MNIST).

    Each image is embedded inside a canonical padded viewport (with ``border_ratio``
    margin) so the distorted photo boundary is visible inside the frame, producing:
      - ``warped_image``: ``[C, H, W]`` in ``[0, 1]``
      - ``clean_image``:  ``[C, H, W]`` in ``[0, 1]``
      - ``gt_flow``:      ``[2, H, W]`` exact normalized unwarping displacement field
      - ``clean_mask``:   ``[1, H, W]`` canonical image-region mask
      - ``warped_mask``:  ``[1, H, W]`` warped image-region mask for IoU evaluation
    """

    def __init__(
        self,
        dataset_name: RealDatasetName = "cifar10",
        data_root: str | Path = "data",
        split: Literal["train", "val"] = "train",
        max_samples: int | None = 2000,
        image_size: int = 64,
        in_channels: int = 3,
        warp_type: WarpType = "both",
        max_displacement: float = 0.22,
        border_ratio: float = 0.125,
        noise_std: float = 0.01,
        seed: int = 42,
        base_dataset: Dataset[Any] | None = None,
    ) -> None:
        self.dataset_name = dataset_name
        self.image_size = int(image_size)
        self.in_channels = int(in_channels)
        self.warp_type: WarpType = warp_type
        self.max_displacement = float(max_displacement)
        self.border_ratio = float(border_ratio)
        self.noise_std = float(noise_std)
        self.seed = int(seed)

        self._base: Dataset[Any] = (
            base_dataset
            if base_dataset is not None
            else _load_torchvision_split(
                dataset_name=dataset_name,
                data_root=Path(data_root),
                train=(split == "train"),
            )
        )
        total_len = len(self._base)  # type: ignore[arg-type]
        self.num_samples = (
            min(int(max_samples), total_len) if max_samples is not None else total_len
        )

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        split: Literal["train", "val"] = "train",
    ) -> RealImageWarpDataset:
        """Instantiate ``RealImageWarpDataset`` from a resolved YAML config."""
        d_cfg = config.get("dataset", {})
        m_cfg = config.get("model", {})
        data_root = Path(str(config.get("data", {}).get("root", "data")))
        base_seed = int(config.get("reproducibility", {}).get("seed", 42))
        split_seed = base_seed if split == "train" else base_seed + 100_000
        max_samples = int(
            d_cfg.get("train_samples", 2000)
            if split == "train"
            else d_cfg.get("val_samples", 400)
        )
        return cls(
            dataset_name=d_cfg.get("source", "cifar10"),
            data_root=data_root,
            split=split,
            max_samples=max_samples,
            image_size=int(d_cfg.get("image_size", 64)),
            in_channels=int(m_cfg.get("in_channels", 3)),
            warp_type=d_cfg.get("warp_type", "both"),
            max_displacement=float(d_cfg.get("max_displacement", 0.22)),
            border_ratio=float(d_cfg.get("border_ratio", 0.125)),
            noise_std=float(d_cfg.get("noise_std", 0.01)),
            seed=split_seed,
        )

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if index < 0 or index >= self.num_samples:
            raise IndexError(f"Index {index} out of range for dataset of size {self.num_samples}.")

        rng = torch.Generator()
        rng.manual_seed(self.seed + index * 9973)

        raw_item = self._base[index]
        pil_img = raw_item[0] if isinstance(raw_item, tuple) else raw_item
        img = (
            pil_img.float()
            if isinstance(pil_img, torch.Tensor)
            else _pil_to_tensor_chw(pil_img, self.in_channels)
        )

        # Embed real image into canonical padded viewport so borders are clearly visible.
        pad = max(2, int(round(self.image_size * self.border_ratio)))
        inner_size = max(8, self.image_size - 2 * pad)
        resized = F.interpolate(
            img.unsqueeze(0),
            size=(inner_size, inner_size),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)

        clean_img = torch.zeros(
            (self.in_channels, self.image_size, self.image_size), dtype=torch.float32
        )
        clean_img[:, pad : pad + inner_size, pad : pad + inner_size] = resized

        clean_mask = torch.zeros((1, self.image_size, self.image_size), dtype=torch.float32)
        clean_mask[:, pad : pad + inner_size, pad : pad + inner_size] = 1.0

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
            padding_mode="zeros",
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
