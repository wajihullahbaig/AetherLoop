"""Frozen DINOv2 Semantic Teacher for REPA / HASTE Alignment & Real Semantic FID.

Implements two high-leverage capabilities from 2025 representation-alignment
literature (*REPA*, ICLR 2025 Oral; *HASTE*, stage-wise alignment decay):

  1. **REPA Auxiliary Loss (`REPAAlignmentLoss`):**
     Projects an intermediate noisy loop feature map ``[B, C, H', W']`` via a
     lightweight trainable 2-layer MLP and maximizes cosine similarity against
     clean spatial patch tokens extracted by a frozen ``timm`` ``DINOv2`` ViT.
     Adds **zero inference overhead** (discarded at sampling time).

  2. **Semantic `DINOv2-FID`:**
     Computes Fréchet Distance on clean global ``DINOv2`` CLS embeddings rather
     than blind 4x4 avg-pooled RGB pixels, matching human perception of object
     structure, sharpness, and realism.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# Standard ImageNet normalization expected by DINOv2
_IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
_IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


class FrozenDINOv2Teacher(nn.Module):
    """Frozen ``timm`` DINOv2 feature extractor (default: ``vit_small_patch14_dinov2.lvd142m``).

    Input:  ``images_m11: [B, 3, H, W]`` clean images in ``[-1, 1]``
    Output:
      - ``extract_cls(images_m11)``:   ``[B, D]`` L2-normalized semantic CLS vectors
      - ``extract_patch_grid(images_m11, target_grid=(h, w))``:
        ``[B, D, target_h, target_w]`` spatial semantic patch features
    """

    def __init__(
        self,
        model_name: str = "vit_small_patch14_dinov2.lvd142m",
        img_size: int = 224,
        backbone_override: nn.Module | None = None,
        embed_dim_override: int | None = None,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.img_size = int(img_size)

        if backbone_override is not None:
            self.backbone = backbone_override
            self.embed_dim = int(embed_dim_override or 384)
        else:
            try:
                import timm
            except ImportError as exc:
                raise RuntimeError(
                    "FrozenDINOv2Teacher requires 'timm'. Install with: pip install timm"
                ) from exc
            self.backbone = timm.create_model(
                model_name,
                pretrained=True,
                num_classes=0,
                img_size=self.img_size,
            )
            self.embed_dim = int(getattr(self.backbone, "num_features", 384))

        # Freeze teacher permanently (zero grads, eval mode always)
        self.backbone.eval()
        for param in self.backbone.parameters():
            param.requires_grad = False

        mean = torch.tensor(_IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(_IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("im_mean", mean)
        self.register_buffer("im_std", std)

    def train(self, mode: bool = True) -> FrozenDINOv2Teacher:
        # Always stay in eval mode regardless of parent model.train() calls.
        super().train(False)
        return self

    def _preprocess(self, images_m11: torch.Tensor) -> torch.Tensor:
        imgs_01 = ((images_m11.float() + 1.0) * 0.5).clamp(0.0, 1.0)
        if imgs_01.shape[2:] != (self.img_size, self.img_size):
            imgs_01 = F.interpolate(
                imgs_01,
                size=(self.img_size, self.img_size),
                mode="bicubic",
                align_corners=False,
            ).clamp(0.0, 1.0)
        mean = self.im_mean.to(device=imgs_01.device, dtype=imgs_01.dtype)
        std = self.im_std.to(device=imgs_01.device, dtype=imgs_01.dtype)
        return (imgs_01 - mean) / std

    @torch.no_grad()
    def extract_cls(self, images_m11: torch.Tensor) -> torch.Tensor:
        """Return ``[B, D]`` frozen global semantic CLS embeddings."""
        x = self._preprocess(images_m11)
        if hasattr(self.backbone, "forward_features"):
            feats = self.backbone.forward_features(x)
            if isinstance(feats, torch.Tensor) and feats.ndim == 3:
                cls_tok = feats[:, 0, :]
            elif isinstance(feats, torch.Tensor) and feats.ndim == 2:
                cls_tok = feats
            else:
                cls_tok = self.backbone(x)
        else:
            cls_tok = self.backbone(x)
        return F.normalize(cls_tok.float(), dim=-1)

    @torch.no_grad()
    def extract_patch_grid(
        self,
        images_m11: torch.Tensor,
        target_grid: tuple[int, int] = (8, 8),
    ) -> torch.Tensor:
        """Return ``[B, D, H', W']`` frozen spatial patch features resized to ``target_grid``."""
        x = self._preprocess(images_m11)
        use_fp16 = x.is_cuda
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
            if hasattr(self.backbone, "forward_features"):
                feats = self.backbone.forward_features(x)
                if feats.ndim == 3:
                    # Drop CLS token (+ any register tokens if present)
                    n_tok = feats.shape[1] - 1
                    side = int(round(n_tok**0.5))
                    if side * side != n_tok:
                        n_tok_no_reg = feats.shape[1] - 5
                        side = int(round(n_tok_no_reg**0.5))
                        patch_toks = feats[:, -side * side :, :]
                    else:
                        patch_toks = feats[:, 1:, :]
                    b, _, d = patch_toks.shape
                    grid = patch_toks.transpose(1, 2).contiguous().view(b, d, side, side)
                elif feats.ndim == 4:
                    grid = feats
                else:
                    raise ValueError(f"Unexpected teacher feature shape: {tuple(feats.shape)}")
            else:
                out = self.backbone(x)
                b, d = out.shape
                grid = out.view(b, d, 1, 1)

        if grid.shape[2:] != target_grid:
            grid = F.interpolate(
                grid.float(), size=target_grid, mode="bilinear", align_corners=False
            )
        return F.normalize(grid.float(), dim=1)


class REPAProjectionLoss(nn.Module):
    """Trainable 1x1 MLP projector + cosine-similarity REPA alignment loss.

    Projects student bottleneck feature map ``[B, student_ch, H', W']`` to the
    frozen teacher's embedding dimension ``[B, teacher_dim, H', W']`` and
    returns ``1 - mean_cosine_similarity(proj, teacher)``.
    """

    def __init__(self, student_channels: int, teacher_dim: int, hidden_dim: int | None = None) -> None:
        super().__init__()
        hid = int(hidden_dim or max(student_channels, teacher_dim))
        self.proj = nn.Sequential(
            nn.Conv2d(student_channels, hid, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(hid, teacher_dim, kernel_size=1),
        )

    def forward(
        self,
        student_feats: torch.Tensor,
        teacher_feats: torch.Tensor,
    ) -> torch.Tensor:
        if student_feats.shape[2:] != teacher_feats.shape[2:]:
            teacher_feats = F.interpolate(
                teacher_feats.float(),
                size=student_feats.shape[2:],
                mode="bilinear",
                align_corners=False,
            )
        proj = F.normalize(self.proj(student_feats).float(), dim=1)
        tgt = F.normalize(teacher_feats.float(), dim=1)
        cos_sim = (proj * tgt).sum(dim=1).mean()
        return 1.0 - cos_sim


@torch.no_grad()
def compute_dinov2_fid(
    teacher: FrozenDINOv2Teacher,
    real_m11: torch.Tensor,
    gen_m11: torch.Tensor,
    batch_size: int = 32,
) -> float:
    """Compute Fréchet Distance (semantic ``DINOv2-FID``) between real and generated images."""
    from src.data.image_gen_dataset import compute_feature_frechet_distance

    device = next(teacher.parameters()).device
    r_chunks: list[torch.Tensor] = []
    g_chunks: list[torch.Tensor] = []
    for i in range(0, real_m11.shape[0], batch_size):
        r_chunks.append(teacher.extract_cls(real_m11[i : i + batch_size].to(device)).cpu())
    for i in range(0, gen_m11.shape[0], batch_size):
        g_chunks.append(teacher.extract_cls(gen_m11[i : i + batch_size].to(device)).cpu())
    return compute_feature_frechet_distance(
        torch.cat(r_chunks, dim=0),
        torch.cat(g_chunks, dim=0),
    )
